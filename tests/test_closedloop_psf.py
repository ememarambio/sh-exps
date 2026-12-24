"""Unit and physics-invariant tests for the closed-loop PSF reconstruction transformer."""

from __future__ import annotations

import ast
from dataclasses import fields, replace
import importlib.util
import inspect
import math
import subprocess
import sys
import types
from functools import lru_cache
from pathlib import Path

import pytest
import torch

from ultimate_project.data import (
    batch_tensor,
    exposure_frames,
    exposure_readings,
    exposure_run_id,
    read_exposures,
    training_scales,
    validate_command_timestamps,
    validate_disjoint_exposure_splits,
)
from ultimate_project.models import (
    MODEL_CHOICES,
    ExposureConfig,
    ExposureMemory,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    TubeMaskPretrainer,
    ViT5Block,
)
from ultimate_project.models.psfr import (
    PupilPatchQueries,
    illuminated_subapertures,
    psf_spatial_softmax,
)
from ultimate_project.optics import calibrated_amplitude, integrated_on_axis_psf
from ultimate_project.training import (
    PSFR_SCHEDULE_CHOICES,
    build_exposure_optimizers,
    build_pretrainer_optimizers,
    clip_psfr_grad_norms,
    companion_checkpoint_path,
    normalize_psf_stamps,
    partition_exposure_parameters,
    partition_pretrainer_parameters,
    psf_hellinger_flux_losses,
    psfr_schedule_bounds,
    psfr_schedule_lr,
    run_psfr_pretrain,
    set_all_lrs,
    supervised_losses,
    validate_psfr_schedule,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

from conftest import best_test_device as _best_test_device  # noqa: E402
from conftest import configured_test_devices as _configured_test_devices  # noqa: E402
from conftest import require_loopback_tcp_port as _require_loopback_tcp_port  # noqa: E402
from conftest import write_mini_specula_exposure as _write_mini_specula_exposure  # noqa: E402


def _extract_return_names(func) -> tuple[str, ...]:
    source = inspect.getsource(func)
    tree = ast.parse(source)
    fn = tree.body[0]
    for node in reversed(fn.body):
        if isinstance(node, ast.Return):
            if node.value is None:
                return ()
            if isinstance(node.value, ast.Name):
                return (node.value.id,)
            if isinstance(node.value, ast.Tuple):
                return tuple(elt.id for elt in node.value.elts if isinstance(elt, ast.Name))
    return ()


@lru_cache(maxsize=1)
def run_dev_notebook() -> tuple[list, dict]:
    """Run dev.py cells with real marimo if installed, or a lightweight shim otherwise."""
    if importlib.util.find_spec("marimo") is not None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import dev

        outputs, defs = dev.app.run()
        return list(outputs), defs

    shim = types.ModuleType("marimo")

    class _MiniCell:
        def __init__(self, app_obj, fn):
            self._app = app_obj
            self._fn = fn

        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

        def run(self):
            outputs, defs = self._app._run_until(self._fn)
            return outputs[-1], defs

    class _MiniApp:
        def __init__(self, **kwargs):
            self._cells = []

        def cell(self, fn=None, **kwargs):
            if fn is None:
                return lambda f: self.cell(f, **kwargs)
            self._cells.append(fn)
            return _MiniCell(self, fn)

        @staticmethod
        def _exec_cell(fn, kwargs):
            names = _extract_return_names(fn)
            if names:
                return fn(**kwargs), names, None
            # Capture Marimo trailing expression output (e.g. `exposure_check\n return`).
            source = inspect.getsource(fn)
            tree = ast.parse(source)
            func_def = tree.body[0]
            func_def.decorator_list = []
            if (
                len(func_def.body) >= 2
                and isinstance(func_def.body[-1], ast.Return)
                and func_def.body[-1].value is None
                and isinstance(func_def.body[-2], ast.Expr)
            ):
                expr_val = func_def.body[-2].value
                out_name = expr_val.id if isinstance(expr_val, ast.Name) else None
                func_def.body[-2] = ast.Return(value=expr_val)
                func_def.body.pop()
                ast.fix_missing_locations(tree)
                ns = dict(fn.__globals__)
                exec(compile(tree, inspect.getsourcefile(fn) or "<cell>", "exec"), ns)
                return ns[fn.__name__](**kwargs), (), out_name
            return fn(**kwargs), (), None

        def _run_until(self, target_fn=None):
            prev_marimo = sys.modules.get("marimo")
            sys.modules["marimo"] = shim
            try:
                defs = {}
                outputs = []
                for fn in self._cells:
                    sig = inspect.signature(fn)
                    kwargs = {name: defs[name] for name in sig.parameters}
                    result, names, out_name = self._exec_cell(fn, kwargs)
                    outputs.append(result)
                    if len(names) == 1:
                        val = result[0] if isinstance(result, tuple) and len(result) == 1 else result
                        defs[names[0]] = val
                    elif len(names) > 1:
                        for name, val in zip(names, result, strict=True):
                            defs[name] = val
                    elif out_name is not None:
                        defs[out_name] = result
                    if target_fn is not None and fn is target_fn:
                        break
                return outputs, defs
            finally:
                if prev_marimo is None:
                    sys.modules.pop("marimo", None)
                else:
                    sys.modules["marimo"] = prev_marimo

        def run(self):
            return self._run_until(None)

    shim.App = _MiniApp
    shim.md = lambda text: text
    shim.notebook_dir = lambda: REPO_ROOT

    prev = sys.modules.get("marimo")
    sys.modules["marimo"] = shim
    try:
        spec = importlib.util.spec_from_file_location("dev", REPO_ROOT / "dev.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["dev"] = module
        spec.loader.exec_module(module)
        outputs, defs = module.app.run()
        return list(outputs), defs
    finally:
        if prev is None:
            sys.modules.pop("marimo", None)
        else:
            sys.modules["marimo"] = prev


def _available_devices() -> list[str]:
    return _configured_test_devices(as_str=True)


def _mini_config(**overrides) -> ExposureConfig:
    base = dict(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=16,
        heads=2,
        encoder_pairs=2,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=4,
        stamp=8,
        fft_size=32,
        encoder_attention="interleaved",
    )
    base.update(overrides)
    return ExposureConfig(**base)


@pytest.mark.parametrize("device", _available_devices())
def test_encoder_dark_subaperture_invariance_and_sparse_telemetry(device: str) -> None:
    torch.manual_seed(7)
    cfg = _mini_config()
    pupil = torch.ones(32, 32)
    pupil[:8, :8] = 0.0  # completely dark top-left subaperture (0, 0)
    adapter = TelemetryAdapter(3, cfg.dim, target_scale=[2.0, 4.0, 8.0])
    model = PSFReconstructionTransformer(
        pupil, cfg, telemetry_adapters={"seeing": adapter}
    ).to(device).eval()

    frames = torch.rand(1, 4, 28, 28, device=device)
    commands = torch.randn(1, 4, cfg.modes, device=device)
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [5.0, -4.0, 2200.0]]], device=device)
    aux = {"seeing": (torch.randn(1, 2, 3, device=device), torch.tensor([[0.5, 2.75]], device=device))}

    perturbed = frames.clone()
    perturbed[:, :, :7, :7] += 500.0

    with torch.no_grad():
        mem_ref = model.encode(frames, commands, telemetry=aux)
        mem_pert = model.encode(perturbed, commands, telemetry=aux)
        out_ref = model(frames, commands, queries, telemetry=aux)
        out_pert = model(perturbed, commands, queries, telemetry=aux)

    assert mem_ref.subapertures.shape == (1, 4, 15, cfg.dim)
    assert mem_ref.context.shape == (1, 2, cfg.dim)
    torch.testing.assert_close(mem_ref.subapertures, mem_pert.subapertures, rtol=0, atol=0)
    torch.testing.assert_close(mem_ref.commands, mem_pert.commands, rtol=0, atol=0)
    torch.testing.assert_close(mem_ref.context, mem_pert.context, rtol=0, atol=0)
    torch.testing.assert_close(out_ref["phase_j_rad"], out_pert["phase_j_rad"], rtol=0, atol=0)
    torch.testing.assert_close(out_ref["psf"], out_pert["psf"], rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["interleaved", "omega"])
def test_encoder_uniform_init_schedules_and_symmetric_exit_rmsnorm(mode: str) -> None:
    torch.manual_seed(11)
    cfg = _mini_config(encoder_pairs=12, encoder_attention=mode, dim=16, heads=2)
    pupil = torch.ones(32, 32)
    adapter = TelemetryAdapter(2, cfg.dim)
    model = PSFReconstructionTransformer(
        pupil, cfg, telemetry_adapters={"probe": adapter}
    ).eval()
    encoder = model.encoder

    assert not hasattr(encoder.spatial, "blocks")
    assert not hasattr(encoder.spatial, "norm")
    assert len(encoder.frame_blocks) == 12
    assert len(encoder.exchange_blocks) == 12
    assert isinstance(encoder.norm, torch.nn.RMSNorm)

    # Every encoder block uses uniform LayerScale=1e-4 and zero linear biases.
    for role, block in encoder.attention_schedule():
        torch.testing.assert_close(block.ls1.gamma, torch.full_like(block.ls1.gamma, 1e-4), rtol=0, atol=0)
        torch.testing.assert_close(block.ls2.gamma, torch.full_like(block.ls2.gamma, 1e-4), rtol=0, atol=0)
        for mod in block.modules():
            if isinstance(mod, torch.nn.Linear) and mod.bias is not None:
                assert torch.all(mod.bias == 0)

    if mode == "omega":
        assert encoder.register_stages == (1, 5, 9)
    else:
        assert encoder.register_stages == ()

    # All three memory streams exit symmetrically RMSNorm-conditioned (unit RMS for unit weights).
    # Scale miniature 6-mode commands so pre-norm variance is O(1) (like 702 real DM modes),
    # keeping RMSNorm's float32 eps term well below 1e-5.
    frames = torch.rand(2, 3, 28, 28) * 10.0
    commands = torch.randn(2, 3, cfg.modes) * 10.0
    aux = {"probe": (torch.randn(2, 2, 2) * 10.0, torch.tensor([[0.25, 1.75], [0.5, 1.5]]))}
    with torch.no_grad():
        memory = model.encode(frames, commands, telemetry=aux)

    for stream in (memory.subapertures, memory.commands, memory.context):
        rms = stream.square().mean(dim=-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(stream, encoder.norm(stream), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("num_frames", [1, 5, 12])
def test_psf_decoder_frame_permutation_symmetry_and_peak_softmax_grad(
    device: str, num_frames: int
) -> None:
    torch.manual_seed(23)
    cfg = _mini_config(psf_depth=2, dim=16, heads=2)
    pupil = torch.ones(32, 32)
    model = PSFReconstructionTransformer(pupil, cfg).to(device).eval()

    # Check ViT5Block-aligned conditioning on FieldPSFDecoder.
    assert isinstance(model.psf_decoder.norm, torch.nn.RMSNorm)
    assert model.psf_decoder.spot_pos_embed.pos_gain.item() == pytest.approx(1.0)
    for block in model.psf_decoder.blocks:
        assert isinstance(block.norm_q, torch.nn.RMSNorm)
        assert isinstance(block.norm_kv, torch.nn.RMSNorm)
        assert isinstance(block.norm2, torch.nn.RMSNorm)
        assert block.mlp.fc1.out_features == 4 * cfg.dim
        torch.testing.assert_close(block.ls1.gamma, torch.full_like(block.ls1.gamma, 1e-4), rtol=0, atol=0)
        torch.testing.assert_close(block.ls2.gamma, torch.full_like(block.ls2.gamma, 1e-4), rtol=0, atol=0)

    active = illuminated_subapertures(model.query_pupil, cfg.patch_grid)
    patch_ids = active.expand(2, num_frames, -1)
    memory = ExposureMemory(
        subapertures=torch.randn(2, num_frames, active.numel(), cfg.dim, device=device),
        commands=torch.randn(2, num_frames, cfg.command_tokens, cfg.dim, device=device),
        patch_ids=patch_ids,
        context=torch.empty(2, 0, cfg.dim, device=device),
    )
    queries = torch.tensor(
        [[[0.0, 0.0, 1250.0], [8.0, -6.0, 2200.0], [-10.5, 10.5, 1250.0]]],
        device=device,
    ).expand(2, -1, -1)

    perm = torch.randperm(num_frames, device=device)
    permuted = ExposureMemory(
        subapertures=memory.subapertures[:, perm],
        commands=memory.commands[:, perm],
        patch_ids=memory.patch_ids[:, perm],
        context=memory.context,
    )

    with torch.no_grad():
        psf_ref = model.psf_decoder(memory, queries)
        psf_perm = model.psf_decoder(permuted, queries)
    torch.testing.assert_close(psf_ref, psf_perm, rtol=1e-5, atol=1e-6)

    # K-only positional injection: changing patch_ids alters attention logits (non-zero diff),
    # while uniform attention (q_proj=0) proves V carries pure unshifted memory content.
    swapped_ids = memory.patch_ids.flip(-1)
    swapped = ExposureMemory(
        subapertures=memory.subapertures,
        commands=memory.commands,
        patch_ids=swapped_ids,
        context=memory.context,
    )
    with torch.no_grad():
        psf_swapped = model.psf_decoder(swapped, queries)
    assert (psf_ref - psf_swapped).abs().max().item() > 0.0

    with torch.no_grad():
        for block in model.psf_decoder.blocks:
            block.cross.q_proj.weight.zero_()
        psf_uniform_a = model.psf_decoder(memory, queries)
        psf_uniform_b = model.psf_decoder(swapped, queries)
    torch.testing.assert_close(psf_uniform_a, psf_uniform_b, rtol=0, atol=0)

    # Peak-zeroed log1p softmax float32 gradient matches float64 exact derivative.
    logits = torch.tensor([[0.0, -20.0]], device=device, dtype=torch.float32, requires_grad=True)
    weights = psf_spatial_softmax(logits)
    (grad,) = torch.autograd.grad(weights[0, 0], logits)
    ref = torch.softmax(logits.detach().cpu().double(), dim=-1)
    small = (ref[0, 0] * ref[0, 1]).float().to(device)
    torch.testing.assert_close(grad[0], torch.stack((small, -small)), atol=0.0, rtol=1e-5)


@pytest.mark.parametrize("device", _available_devices())
def test_psf_decoder_dm_command_sensitivity_and_key_slot_grad(device: str) -> None:
    torch.manual_seed(29)
    cfg = _mini_config(psf_depth=1, dim=16, heads=2)
    pupil = torch.ones(32, 32)
    model = PSFReconstructionTransformer(pupil, cfg).to(device).train()

    active = illuminated_subapertures(model.query_pupil, cfg.patch_grid)
    patch_ids = active.expand(2, 4, -1)
    subaps = torch.randn(2, 4, active.numel(), cfg.dim, device=device)
    cmds_a = torch.randn(2, 4, cfg.command_tokens, cfg.dim, device=device)
    cmds_b = cmds_a + 2.5
    empty_ctx = torch.empty(2, 0, cfg.dim, device=device)
    queries = torch.tensor(
        [[[0.0, 0.0, 1250.0], [7.5, -5.0, 2200.0]]],
        device=device,
    ).expand(2, -1, -1)

    mem_a = ExposureMemory(subaps, cmds_a, patch_ids, empty_ctx)
    mem_b = ExposureMemory(subaps, cmds_b, patch_ids, empty_ctx)

    psf_a = model.psf_decoder(mem_a, queries)
    with torch.no_grad():
        psf_b = model.psf_decoder(mem_b, queries)
    assert (psf_a.detach() - psf_b).abs().max().item() > 0.0

    # Weighted scalar loss so spatial softmax gradient doesn't cancel over constant sum.
    weights = torch.linspace(0.5, 1.5, cfg.stamp * cfg.stamp, device=device).view(1, 1, cfg.stamp, cfg.stamp)
    loss = (psf_a * weights).sum()
    loss.backward()
    cmd_grad = model.psf_decoder.command_key_ids.grad
    assert cmd_grad is not None
    assert cmd_grad.isfinite().all()
    assert cmd_grad.abs().max().item() > 0.0


@pytest.mark.parametrize("device", _available_devices())
def test_pretrain_key_pos_k_only_unshifted_values_and_relative_time_rope(device: str) -> None:
    torch.manual_seed(43)
    cfg = _mini_config(
        frame_size=14, patch_grid=2, modes=4, command_tokens=2, dim=16, heads=2, encoder_pairs=1, stamp=4, fft_size=16
    )
    pupil = torch.ones(16, 16)
    pupil[:8, :8] = 0.0

    # DDP-safe context_type gating: None when no auxiliary adapters are registered.
    bare_model = PSFReconstructionTransformer(pupil, cfg).to(device)
    bare_trainer = TubeMaskPretrainer(bare_model).to(device)
    assert bare_trainer.context_type is None

    # Full pretrainer with auxiliary adapter: unit pos_gain on both query_position and spot_pos_embed.
    model = PSFReconstructionTransformer(
        pupil, cfg, telemetry_adapters={"probe": TelemetryAdapter(2, cfg.dim)}
    ).to(device).eval()
    trainer = TubeMaskPretrainer(model).to(device).eval()
    assert trainer.context_type is not None
    torch.testing.assert_close(
        trainer.query_position.pos_gain, torch.ones_like(trainer.query_position.pos_gain), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        trainer.spot_pos_embed.pos_gain, torch.ones_like(trainer.spot_pos_embed.pos_gain), rtol=0.0, atol=0.0
    )

    frames = torch.randn(2, 6, 14, 14, device=device)
    commands = torch.randn(2, 6, 4, device=device)
    probe_vals = torch.randn(2, 4, 2, device=device)
    probe_times = torch.tensor([[0.0, 1.25, 3.5, 5.0]], device=device).expand(2, -1)

    def _run():
        return trainer(
            frames,
            [10.0, 0.0],
            dm_commands=commands,
            telemetry={"probe": (probe_vals, probe_times)},
            subaperture_pitch_m=0.02,
            cadence_s=0.002,
            mask_fraction=0.5,
            source_dropout=0.0,
            generator=torch.Generator(device=device).manual_seed(9),
        )

    with torch.no_grad():
        base = _run()
        assert base["visible_rows"]["dm"].shape[1] > 0
        assert base["visible_rows"]["probe"].shape[1] > 0

        # Perturbing spot_type, command_key_ids, and context_type must each alter predictions under normal weights.
        for attr in ("spot_type", "command_key_ids", "context_type"):
            param = getattr(trainer, attr)
            saved = param.clone()
            param.add_(3.0)
            pert = _run()
            param.copy_(saved)
            assert (pert["predicted_asinh_electrons"] - base["predicted_asinh_electrons"]).abs().max().item() > 0.0
            for head_name in pert["telemetry_predictions"]:
                assert (
                    pert["telemetry_predictions"][head_name] - base["telemetry_predictions"][head_name]
                ).abs().max().item() > 0.0

        # Direct KeyPosRotaryCrossBlock checks: V unshifted at q_proj=0, and 1D relative time RoPE shift invariance.
        block = trainer.cross
        q = torch.randn(2, 5, cfg.dim, device=device)
        mem = torch.randn(2, 11, cfg.dim, device=device)
        kp_a = torch.randn(2, 11, cfg.dim, device=device)
        kp_b = kp_a + 4.0
        qt = torch.tensor([[0.0, 1.5, 2.0, 4.0, 5.25], [1.0, 2.0, 3.0, 4.0, 5.0]], device=device)
        kt = torch.linspace(0.0, 5.0, 11, device=device).unsqueeze(0).expand(2, -1)

        # Normal weights: key_pos alters output, and equal time shift (+17) preserves output via relative 1D RoPE.
        out_a = block(q, mem, kp_a, query_times=qt, key_times=kt)
        out_b = block(q, mem, kp_b, query_times=qt, key_times=kt)
        assert (out_a - out_b).abs().max().item() > 0.0

        out_shifted = block(q, mem, kp_a, query_times=qt + 17.0, key_times=kt + 17.0)
        torch.testing.assert_close(out_a, out_shifted, atol=1e-5, rtol=1e-5)

        out_rel_changed = block(q, mem, kp_a, query_times=qt + 3.0, key_times=kt)
        assert (out_a - out_rel_changed).abs().max().item() > 0.0

        # TelemetryReadout also preserves relative 1D time shift invariance.
        readout = trainer.source_heads["dm"]
        r_a = readout(qt, mem, kp_a, kt)
        r_shifted = readout(qt + 17.0, mem, kp_a, kt + 17.0)
        torch.testing.assert_close(r_a, r_shifted, atol=1e-5, rtol=1e-5)

        # At q_proj.weight == 0 (uniform attention weights), changing key_pos leaves outputs invariant -> V unshifted!
        for blk in (trainer.cross, trainer.source_heads["dm"].cross):
            blk.cross.q_proj.weight.zero_()
        torch.testing.assert_close(
            block(q, mem, kp_a, query_times=qt, key_times=kt),
            block(q, mem, kp_b, query_times=qt, key_times=kt),
            atol=1e-6,
            rtol=0.0,
        )
        torch.testing.assert_close(
            readout(qt, mem, kp_a, kt),
            readout(qt, mem, kp_b, kt),
            atol=1e-6,
            rtol=0.0,
        )


@pytest.mark.parametrize("device", _available_devices())
def test_optics_pinhole_piston_invariance_and_wavelength_scaling(device: str) -> None:
    cfg = types.SimpleNamespace(stamp=128, fft_size=512, frame_chunk=2, ref_nm=1250.0)
    pinhole = torch.zeros(256, 256, device=device)
    pinhole[120, 130] = 1.0
    phase = torch.randn(2, 3, 256, 256, device=device)
    wavelengths = torch.tensor([1250.0, 2200.0], device=device)

    flat = integrated_on_axis_psf(phase, pinhole, wavelengths, cfg)
    expected = torch.full((2, 128, 128), 1.0 / (512.0**2), device=device)
    torch.testing.assert_close(flat, expected, atol=1e-7, rtol=0.0)
    torch.testing.assert_close(
        flat.sum(dim=(-1, -2)),
        torch.full((2,), (128.0**2) / (512.0**2), device=device),
        atol=1e-7,
        rtol=0.0,
    )

    # Illuminated circular pupil: verify per-frame piston invariance and 1250 / lambda scaling.
    coords = torch.linspace(-1.0, 1.0, 256, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pupil = (((xx**2 + yy**2) <= 0.9**2) & ((xx**2 + yy**2) >= 0.3**2)).float()
    torch.manual_seed(31)
    phi_j = (torch.randn(1, 3, 256, 256, device=device) * 0.4) * pupil
    pistons = torch.tensor([[[[1.7]], [[-2.3]], [[0.9]]]], device=device)
    phi_shifted = phi_j + pistons * pupil

    psf_ref = integrated_on_axis_psf(phi_j, pupil, torch.tensor([1250.0], device=device), cfg)
    psf_shifted = integrated_on_axis_psf(phi_shifted, pupil, torch.tensor([1250.0], device=device), cfg)
    torch.testing.assert_close(psf_ref, psf_shifted, atol=1e-6, rtol=0.0)

    psf_k = integrated_on_axis_psf(phi_j, pupil, torch.tensor([2200.0], device=device), cfg)
    psf_k_scaled_at_j = integrated_on_axis_psf(
        phi_j * (1250.0 / 2200.0), pupil, torch.tensor([1250.0], device=device), cfg
    )
    torch.testing.assert_close(psf_k, psf_k_scaled_at_j, atol=1e-6, rtol=0.0)

    if device == "cpu":
        psf_f64 = integrated_on_axis_psf(
            phi_j.double(), pupil, torch.tensor([1250.0]), cfg
        )
        assert psf_f64.dtype == torch.float64
        torch.testing.assert_close(psf_f64.float(), psf_ref, atol=1e-6, rtol=0.0)


def test_phase_decoder_adapter_encoder_uniform_init_and_unit_pos_gain() -> None:
    torch.manual_seed(19)
    cfg = _mini_config(dim=64, heads=4, phase_depth=2)
    pupil = torch.ones(32, 32)
    adapter = TelemetryAdapter(8, cfg.dim)
    model = PSFReconstructionTransformer(
        pupil, cfg, telemetry_adapters={"seeing": adapter}
    )

    # Step-0 O(1) spatial gain on encoder and pupil queries.
    torch.testing.assert_close(
        model.encoder.spatial.pos_embed.pos_gain,
        torch.ones_like(model.encoder.spatial.pos_embed.pos_gain),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        model.phase_decoder.query_embed.position.pos_gain,
        torch.ones_like(model.phase_decoder.query_embed.position.pos_gain),
        rtol=0.0,
        atol=0.0,
    )
    standalone_queries = PupilPatchQueries(cfg, (32, 32))
    torch.testing.assert_close(
        standalone_queries.position.pos_gain,
        torch.ones_like(standalone_queries.position.pos_gain),
        rtol=0.0,
        atol=0.0,
    )

    # Uniform trunc_normal_(std=0.02) weights and exact zero linear biases (no Kaiming biases).
    for module in (model.phase_decoder, adapter):
        for sub in module.modules():
            if isinstance(sub, torch.nn.Linear):
                assert sub.weight.abs().max().item() < 0.15
                if sub.bias is not None:
                    torch.testing.assert_close(sub.bias, torch.zeros_like(sub.bias), rtol=0.0, atol=0.0)

    assert 0.015 < model.phase_decoder.phase_head.weight.std().item() < 0.025
    assert 0.015 < adapter.projection.weight.std().item() < 0.025

    # Uniform interior pupil tiles remain spatially distinct at step 0.
    with torch.no_grad():
        q = model.phase_decoder.query_embed(pupil)  # [1, 16, 64]
    assert torch.pdist(q[0]).min().item() > 1e-2


def test_optics_standalone_invalid_pupil_rejected() -> None:
    cfg = types.SimpleNamespace(stamp=8, fft_size=32, frame_chunk=4, ref_nm=1250.0)
    phase = torch.zeros(1, 2, 16, 16)
    wl = torch.tensor([1250.0])

    # Valid calibrated_amplitude returns detached float32 clone.
    src = torch.ones(16, 16, dtype=torch.float64, requires_grad=True)
    cal = calibrated_amplitude(src)
    assert cal.dtype == torch.float32
    assert not cal.requires_grad
    assert cal.data_ptr() != src.data_ptr()

    # Non-2D pupil
    with pytest.raises(ValueError, match="2D"):
        calibrated_amplitude(torch.ones(1, 16, 16))
    with pytest.raises(ValueError, match="2D"):
        integrated_on_axis_psf(phase, torch.ones(1, 16, 16), wl, cfg)

    # All-zero pupil (would otherwise divide 0 / 0 -> NaN)
    with pytest.raises(ValueError, match="illuminated"):
        calibrated_amplitude(torch.zeros(16, 16))
    with pytest.raises(ValueError, match="illuminated"):
        integrated_on_axis_psf(phase, torch.zeros(16, 16), wl, cfg)

    # Negative pupil pixel
    neg = torch.ones(16, 16)
    neg[0, 0] = -0.1
    with pytest.raises(ValueError, match="nonnegative"):
        calibrated_amplitude(neg)
    with pytest.raises(ValueError, match="nonnegative"):
        integrated_on_axis_psf(phase, neg, wl, cfg)

    # Non-finite pupil pixel
    for bad_val in (float("nan"), float("inf")):
        bad = torch.ones(16, 16)
        bad[1, 1] = bad_val
        with pytest.raises(ValueError, match="finite"):
            calibrated_amplitude(bad)
        with pytest.raises(ValueError, match="finite"):
            integrated_on_axis_psf(phase, bad, wl, cfg)

    # Invalid phase shape/empty time, invalid wavelength, sub-Nyquist FFT grid, and stamp > fft_size
    valid_pupil = torch.ones(16, 16)
    with pytest.raises(ValueError, match="nonempty phase window"):
        integrated_on_axis_psf(torch.zeros(1, 0, 16, 16), valid_pupil, wl, cfg)
    with pytest.raises(ValueError, match="wavelength"):
        integrated_on_axis_psf(phase, valid_pupil, torch.tensor([0.0]), cfg)
    with pytest.raises(ValueError, match="FFT grid"):
        integrated_on_axis_psf(
            phase,
            valid_pupil,
            wl,
            types.SimpleNamespace(stamp=8, fft_size=8, frame_chunk=4, ref_nm=1250.0),
        )
    with pytest.raises(ValueError, match="Nyquist"):
        integrated_on_axis_psf(
            phase,
            valid_pupil,
            wl,
            types.SimpleNamespace(stamp=8, fft_size=30, frame_chunk=4, ref_nm=1250.0),
        )
    with pytest.raises(ValueError, match="stamp"):
        integrated_on_axis_psf(
            phase,
            valid_pupil,
            wl,
            types.SimpleNamespace(stamp=34, fft_size=32, frame_chunk=4, ref_nm=1250.0),
        )
    with pytest.raises(ValueError, match="crop symmetrically"):
        ExposureConfig(stamp=64, fft_size=32)


@pytest.mark.parametrize("device", _available_devices())
def test_optics_fraunhofer_airy_tiptilt_and_marechal_invariants(device: str) -> None:
    import math

    cfg = types.SimpleNamespace(stamp=128, fft_size=512, frame_chunk=2, ref_nm=1250.0)
    integrated_psf = integrated_on_axis_psf

    n_pupil = 256
    n_fft = 512
    center = 64
    idx = torch.arange(n_pupil, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(idx, idx, indexing="ij")
    rr = torch.sqrt((xx - 127.5) ** 2 + (yy - 127.5) ** 2)
    circ_pupil = (rr <= 128.0).float()
    ann_pupil = ((rr <= 128.0) & (rr >= 0.33 * 128.0)).float()
    gray_pupil = torch.where(rr <= 128.0, 0.25 + 0.70 * torch.exp(-1.5 * (rr / 128.0).square()), torch.zeros_like(rr))

    zero_phase = torch.zeros(1, 1, n_pupil, n_pupil, device=device, dtype=torch.float32)
    wl_j = torch.tensor([1250.0], device=device)
    wl_k = torch.tensor([2200.0], device=device)

    # B1: Flat-wavefront circular, annular, and gray-apodized Fraunhofer diffraction peak + Parseval amplitude + Airy dark ring.
    for pupil in (circ_pupil, ann_pupil, gray_pupil):
        psf = integrated_psf(zero_phase, pupil, wl_j, cfg)[0]  # [128, 128]
        peak_flat = int(psf.argmax().item())
        peak_row, peak_col = divmod(peak_flat, 128)
        assert (peak_row, peak_col) == (center, center)

        expected_peak = (pupil.sum() ** 2) / ((n_fft**2) * pupil.square().sum())
        torch.testing.assert_close(psf[center, center], expected_peak, rtol=1e-6, atol=0.0)

    # Exact discrete lattice radii r = sqrt(dx^2 + dy^2) on filled circular aperture: first local minimum (Airy dark ring).
    psf_circ = integrated_psf(zero_phase, circ_pupil, wl_j, cfg)[0].cpu()
    peak_val = float(psf_circ[center, center].item())
    s_idx = torch.arange(128) - center
    dy_s, dx_s = torch.meshgrid(s_idx, s_idx, indexing="ij")
    r2_s = dx_s * dx_s + dy_s * dy_s
    ring_radii = []
    ring_means = []
    for r2_val in sorted(int(v) for v in torch.unique(r2_s[(r2_s > 0) & (r2_s <= 16)]).tolist()):
        ring_radii.append(math.sqrt(r2_val))
        ring_means.append(float(psf_circ[r2_s == r2_val].mean().item()))
    first_min_i = next(
        i for i in range(1, len(ring_means) - 1) if ring_means[i] < ring_means[i - 1] and ring_means[i] < ring_means[i + 1]
    )
    r_min = ring_radii[first_min_i]
    assert abs(r_min - 2.44) <= 0.35
    assert ring_means[first_min_i] < 0.01 * peak_val

    # B2: Signed linear tip/tilt (+4 cycles across 256 px) at J (1250 nm) and K (2200 nm).
    def _window_centroid(img: torch.Tensor, row0: int, col0: int, half: int = 5) -> tuple[float, float]:
        r_slice = slice(row0 - half, row0 + half + 1)
        c_slice = slice(col0 - half, col0 + half + 1)
        patch = img[r_slice, c_slice].double()
        rows = torch.arange(row0 - half, row0 + half + 1, dtype=torch.float64)[:, None]
        cols = torch.arange(col0 - half, col0 + half + 1, dtype=torch.float64)[None, :]
        mass = patch.sum()
        cy = float((patch * rows).sum().item() / mass.item())
        cx = float((patch * cols).sum().item() / mass.item())
        return cx - center, cy - center

    k0 = 4.0
    phi_x = (2.0 * math.pi * k0 * xx / float(n_pupil))[None, None] * circ_pupil
    phi_y = (2.0 * math.pi * k0 * yy / float(n_pupil))[None, None] * circ_pupil

    # J-band: exact (+8.0, 0.0) and (0.0, +8.0) px signed peak and centroid shifts.
    psf_jx = integrated_psf(phi_x, circ_pupil, wl_j, cfg)[0].cpu()
    psf_jy = integrated_psf(phi_y, circ_pupil, wl_j, cfg)[0].cpu()
    assert divmod(int(psf_jx.argmax().item()), 128) == (center, center + 8)
    assert divmod(int(psf_jy.argmax().item()), 128) == (center + 8, center)
    dx_jx, dy_jx = _window_centroid(psf_jx, center, center + 8)
    dx_jy, dy_jy = _window_centroid(psf_jy, center + 8, center)
    assert abs(dx_jx - 8.0) <= 0.05 and abs(dy_jx) <= 0.05
    assert abs(dx_jy) <= 0.05 and abs(dy_jy - 8.0) <= 0.05

    # K-band: signed window centroid scales by 1250 / 2200 (+4.545 px), nearest integer peak at +5 px (index 69).
    k_shift = 8.0 * (1250.0 / 2200.0)
    psf_kx = integrated_psf(phi_x, circ_pupil, wl_k, cfg)[0].cpu()
    psf_ky = integrated_psf(phi_y, circ_pupil, wl_k, cfg)[0].cpu()
    assert divmod(int(psf_kx.argmax().item()), 128) == (center, center + 5)
    assert divmod(int(psf_ky.argmax().item()), 128) == (center + 5, center)
    dx_kx, dy_kx = _window_centroid(psf_kx, center, center + 5)
    dx_ky, dy_ky = _window_centroid(psf_ky, center + 5, center)
    assert abs(dx_kx - k_shift) <= 0.10 and abs(dy_kx) <= 0.05
    assert abs(dx_ky) <= 0.05 and abs(dy_ky - k_shift) <= 0.10

    # B2b: T=2 opposing tilt [+4 px, -4 px] (zero time-average phase) produces bimodal half-height peaks, not a central Airy peak.
    opposing_x = torch.cat([0.5 * phi_x, -0.5 * phi_x], dim=1)  # [1, 2, 256, 256]
    assert float(opposing_x.mean(dim=1).abs().max().item()) == 0.0
    psf_opposing = integrated_psf(opposing_x, circ_pupil, wl_j, cfg)[0].cpu()
    assert float(psf_opposing[center, center + 4].item()) == pytest.approx(0.5 * peak_val, rel=2e-2)
    assert float(psf_opposing[center, center - 4].item()) == pytest.approx(0.5 * peak_val, rel=2e-2)
    assert float(psf_opposing[center, center].item()) < 0.02 * peak_val

    # B3: Coherent Fraunhofer Strehl vs Maréchal limit exp(-sigma_phi^2) at sigma_phi = 0.15 rad.
    xn = (xx - 127.5) / 128.0
    yn = (yy - 127.5) / 128.0
    raw = (2.0 * (xn**2 + yn**2) - 1.0) + 0.7 * (xn**2 - yn**2) + 0.5 * (2.0 * xn * yn)
    active = circ_pupil > 0
    aberr = torch.zeros_like(raw)
    vals = raw[active]
    vals = vals - vals.mean()
    sigma_phi = 0.15
    vals = vals * (sigma_phi / vals.square().mean().sqrt())
    aberr[active] = vals
    psf_aberr = integrated_psf(aberr[None, None], circ_pupil, wl_j, cfg)[0].cpu()
    strehl = float(psf_aberr[center, center].item()) / peak_val
    assert abs(strehl - math.exp(-(sigma_phi**2))) <= 2e-3


def test_supervised_losses_piston_guard_and_stamp_flux_validation() -> None:
    pupil = torch.ones(16, 16)
    pupil[:4, :4] = 0.0
    illuminated = pupil > 0
    torch.manual_seed(5)
    target_phase = torch.randn(2, 4, 16, 16) * pupil
    pred_phase = torch.randn(2, 4, 16, 16) * pupil

    raw_stamp = torch.rand(2, 3, 8, 8)
    raw_stamp = raw_stamp / raw_stamp.sum(dim=(-1, -2), keepdim=True) * 0.85
    pred_psf = raw_stamp.clone()
    output = {"phase_j_rad": pred_phase, "psf": pred_psf}

    phase_rms = 2.0
    loss_a, shape_a, flux_a = supervised_losses(output, target_phase, raw_stamp, pupil, phase_rms=phase_rms)
    assert loss_a.dtype == torch.float32
    assert shape_a.dtype == torch.float32
    assert flux_a.dtype == torch.float32
    assert shape_a.item() == pytest.approx(0.0, abs=1e-6)
    assert flux_a.item() == pytest.approx(0.0, abs=1e-6)

    # Direct psf_hellinger_flux_losses matches supervised_losses shape/flux components.
    shape_direct, flux_direct = psf_hellinger_flux_losses(pred_psf, raw_stamp)
    torch.testing.assert_close(shape_direct, shape_a, rtol=0.0, atol=0.0)
    torch.testing.assert_close(flux_direct, flux_a, rtol=0.0, atol=0.0)

    # Arbitrary per-frame piston added to target_phase must leave supervised phase loss unchanged.
    piston_offsets = torch.tensor([[[[3.5]], [[-1.2]], [[0.8]], [[4.1]]], [[[-2.0]], [[1.5]], [[-0.7]], [[2.2]]]])
    shifted_target = target_phase + piston_offsets * pupil
    loss_b, _, _ = supervised_losses(output, shifted_target, raw_stamp, pupil, phase_rms=phase_rms)
    torch.testing.assert_close(loss_a, loss_b, atol=1e-6, rtol=0.0)

    # Adding constant delta_c to predicted phase against zero-mean target increases loss by (delta_c / phase_rms)^2.
    zero_target = torch.zeros_like(target_phase)
    delta_c = 1.4
    base_pred = torch.zeros_like(pred_phase)
    base_loss, _, _ = supervised_losses({"phase_j_rad": base_pred, "psf": pred_psf}, zero_target, raw_stamp, pupil, phase_rms=phase_rms)
    shifted_pred = base_pred + delta_c * illuminated.float()
    penalized_loss, _, _ = supervised_losses({"phase_j_rad": shifted_pred, "psf": pred_psf}, zero_target, raw_stamp, pupil, phase_rms=phase_rms)
    torch.testing.assert_close(
        penalized_loss - base_loss,
        torch.tensor((delta_c / phase_rms) ** 2),
        atol=1e-6,
        rtol=0.0,
    )

    # Summed 100-frame SPECULA cubes normalize cleanly via normalize_psf_stamps (preserving float64),
    # and fail fast if un-divided or given invalid n_frames / phase_rms.
    summed = raw_stamp * 100.0
    normalized = normalize_psf_stamps(summed, n_frames=100)
    assert normalized.dtype == torch.float32
    torch.testing.assert_close(normalized, raw_stamp, atol=1e-6, rtol=1e-6)
    normalized_f64 = normalize_psf_stamps(summed.double(), n_frames=100)
    assert normalized_f64.dtype == torch.float64
    torch.testing.assert_close(normalized_f64.float(), raw_stamp, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="n_frames"):
        normalize_psf_stamps(summed, n_frames=0)
    with pytest.raises(ValueError, match="n_frames"):
        normalize_psf_stamps(summed, n_frames=True)
    with pytest.raises(ValueError, match="phase_rms"):
        supervised_losses(output, target_phase, raw_stamp, pupil, phase_rms=0.0)
    with pytest.raises(ValueError, match="phase_rms"):
        supervised_losses(output, target_phase, raw_stamp, pupil, phase_rms=True)
    with pytest.raises(ValueError, match="n_frames"):
        supervised_losses(output, target_phase, summed, pupil, phase_rms=phase_rms)

    neg_stamp = raw_stamp.clone()
    neg_stamp[0, 0, 0, 0] = -1e-3
    with pytest.raises(ValueError, match="nonnegative"):
        supervised_losses(output, target_phase, neg_stamp, pupil, phase_rms=phase_rms)


def test_on_axis_consistency_detached_default_and_undetached_backprop() -> None:
    torch.manual_seed(17)
    cfg = _mini_config(encoder_pairs=1, psf_depth=1, phase_depth=1, stamp=8, fft_size=64)
    pupil = torch.ones(32, 32)
    pupil[0, 0] = 0.0
    model = PSFReconstructionTransformer(pupil, cfg).train()

    frames = torch.rand(1, 3, 28, 28)
    commands = torch.randn(1, 3, cfg.modes)
    # Include tiny 1e-7 arcsec float jitter on the on-axis query (within default atol=1e-6).
    queries = torch.tensor([[[1e-7, -1e-7, 1250.0], [6.0, -4.0, 2200.0], [0.0, 0.0, 2200.0]]])

    out = model(frames, commands, queries)
    detached_loss = model.on_axis_consistency(out, queries)
    assert detached_loss.item() >= 0.0
    detached_loss.backward(retain_graph=True)
    assert model.phase_decoder.phase_head.weight.grad is None
    assert model.psf_decoder.image.weight.grad is not None
    assert model.psf_decoder.image.weight.grad.abs().max().item() > 0.0

    model.zero_grad(set_to_none=True)
    two_sided_loss = model.on_axis_consistency(out, queries, detach_propagated=False)
    torch.testing.assert_close(two_sided_loss, detached_loss, atol=1e-7, rtol=0.0)
    two_sided_loss.backward()
    assert model.phase_decoder.phase_head.weight.grad is not None
    assert model.phase_decoder.phase_head.weight.grad.isfinite().all()
    assert model.phase_decoder.phase_head.weight.grad.abs().max().item() > 0.0
    assert model.psf_decoder.image.weight.grad is not None
    assert model.psf_decoder.image.weight.grad.abs().max().item() > 0.0


@pytest.mark.parametrize("device", _available_devices())
def test_optimizer_muon_adamw_disjoint_complete_partition(device: str) -> None:
    torch.manual_seed(11)
    cfg = _mini_config(encoder_pairs=2, phase_depth=2, psf_depth=2)
    pupil = torch.ones(32, 32)
    adapter = TelemetryAdapter(3, cfg.dim)
    model = PSFReconstructionTransformer(
        pupil, cfg, telemetry_adapters={"probe": adapter}
    ).to(device)

    muon_params, decay_params, no_decay_params = partition_exposure_parameters(model)
    muon_ids = {id(p) for p in muon_params}
    decay_ids = {id(p) for p in decay_params}
    no_decay_ids = {id(p) for p in no_decay_params}
    all_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}

    # Strict 3-way disjointness and 100% parameter coverage.
    assert len(muon_params) == len(muon_ids)
    assert len(decay_params) == len(decay_ids)
    assert len(no_decay_params) == len(no_decay_ids)
    assert muon_ids.isdisjoint(decay_ids)
    assert muon_ids.isdisjoint(no_decay_ids)
    assert decay_ids.isdisjoint(no_decay_ids)
    assert (muon_ids | decay_ids | no_decay_ids) == all_trainable_ids

    # Every hidden Linear weight in encoder, phase_decoder.blocks, and psf_decoder.blocks is in Muon,
    # while block biases, RMSNorm weights, and LayerScale gammas are in AdamW no_decay.
    for block in (
        *[b for _, b in model.encoder.attention_schedule()],
        *model.phase_decoder.blocks,
        *model.psf_decoder.blocks,
    ):
        for mod in block.modules():
            if isinstance(mod, torch.nn.Linear):
                assert id(mod.weight) in muon_ids
                if mod.bias is not None:
                    assert id(mod.bias) in no_decay_ids
            elif isinstance(mod, torch.nn.RMSNorm):
                assert id(mod.weight) in no_decay_ids

    # Non-block Linear & Conv2d weights stay in AdamW group 0 (decay).
    for param in (
        model.encoder.spatial.patch_embed.proj.weight,
        model.encoder.spatial.pos_embed.proj.weight,
        model.encoder.spatial.command_proj.weight,
        model.encoder.telemetry_adapters["probe"].projection.weight,
        model.phase_decoder.query_embed.projection.weight,
        model.phase_decoder.query_embed.position.proj.weight,
        model.phase_decoder.phase_head.weight,
        model.psf_decoder.embed[0].weight,
        model.psf_decoder.embed[2].weight,
        model.psf_decoder.spot_pos_embed.proj.weight,
        model.psf_decoder.image.weight,
        model.psf_decoder.flux.weight,
    ):
        assert id(param) in decay_ids

    # RMSNorm, LayerScale, 0D pos_gain, biases, and 3D/4D register/slot/modality tokens stay in AdamW group 1 (no_decay).
    for param in (
        model.encoder.spatial.patch_embed.proj.bias,
        model.encoder.spatial.pos_embed.pos_gain,
        model.encoder.spatial.command_ids,
        model.encoder.spatial.register_tokens,
        model.encoder.norm.weight,
        model.encoder.frame_blocks[0].ls1.gamma,
        model.phase_decoder.query_embed.position.pos_gain,
        model.phase_decoder.norm.weight,
        model.phase_decoder.phase_head.bias,
        model.psf_decoder.spot_pos_embed.pos_gain,
        model.psf_decoder.spot_type,
        model.psf_decoder.command_key_ids,
        model.psf_decoder.context_type,
        model.psf_decoder.norm.weight,
        model.psf_decoder.image.bias,
        model.psf_decoder.flux.bias,
    ):
        assert id(param) in no_decay_ids

    if hasattr(torch.optim, "Muon"):
        muon, adamw = build_exposure_optimizers(model)
        assert len(muon.param_groups) == 1
        assert len(muon.param_groups[0]["params"]) == len(muon_params)
        assert muon.param_groups[0]["lr"] == pytest.approx(2e-4)
        assert muon.param_groups[0]["momentum"] == pytest.approx(0.95)
        assert muon.param_groups[0]["nesterov"] is True
        assert muon.param_groups[0]["weight_decay"] == pytest.approx(0.05)
        assert muon.param_groups[0]["adjust_lr_fn"] == "match_rms_adamw"

        assert len(adamw.param_groups) == 2
        assert len(adamw.param_groups[0]["params"]) == len(decay_params)
        assert len(adamw.param_groups[1]["params"]) == len(no_decay_params)
        assert adamw.param_groups[0]["lr"] == pytest.approx(2e-4)
        assert adamw.param_groups[1]["lr"] == pytest.approx(2e-4)
        assert adamw.param_groups[0]["betas"] == (0.9, 0.95)
        assert adamw.param_groups[1]["betas"] == (0.9, 0.95)
        assert adamw.param_groups[0]["weight_decay"] == pytest.approx(0.05)
        assert adamw.param_groups[1]["weight_decay"] == pytest.approx(0.0)

        # With exact zero gradients, AdamW group 1 (no_decay) experiences bitwise zero shrinkage,
        # while non-zero weights in group 0 (decay) shrink by (1 - lr * weight_decay).
        with torch.no_grad():
            model.psf_decoder.flux.bias.fill_(1.25)
        before_no_decay = [p.detach().clone() for p in no_decay_params]
        before_cmd_proj = model.encoder.spatial.command_proj.weight.detach().clone()
        for p in decay_params + no_decay_params:
            p.grad = torch.zeros_like(p)
        adamw.step()
        for p, orig in zip(no_decay_params, before_no_decay, strict=True):
            torch.testing.assert_close(p, orig, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            model.encoder.spatial.command_proj.weight,
            before_cmd_proj * (1.0 - 2e-4 * 0.05),
            rtol=1e-6,
            atol=1e-7,
        )


@pytest.mark.parametrize("device", _available_devices())
def test_clip_psfr_grad_norms_independent_pools_and_nonfinite_guard(device: str) -> None:
    torch.manual_seed(23)
    cfg = _mini_config(encoder_pairs=1, phase_depth=1, psf_depth=1)
    model = PSFReconstructionTransformer(torch.ones(32, 32), cfg).to(device)
    muon_params, decay_params, no_decay_params = partition_exposure_parameters(model)
    adamw_params = decay_params + no_decay_params

    for p in muon_params + adamw_params:
        p.grad = torch.zeros_like(p)

    # Give Muon pool exact Euclidean norm 0.5 across two block matrices (0.3, 0.4)
    # and AdamW readout pool exact Euclidean norm 50.0 across image weight & bias (30.0, 40.0).
    m0 = muon_params[0].grad.view(-1)
    m1 = muon_params[1].grad.view(-1)
    m0[0] = 0.3
    m1[0] = 0.4
    orig_m0 = muon_params[0].grad.clone()
    orig_m1 = muon_params[1].grad.clone()

    img_w = model.psf_decoder.image.weight.grad.view(-1)
    img_b = model.psf_decoder.image.bias.grad.view(-1)
    img_w[0] = 30.0
    img_b[0] = 40.0

    muon_norm, adamw_norm = clip_psfr_grad_norms(muon_params, adamw_params, max_norm=1.0)
    assert muon_norm == pytest.approx(0.5, rel=1e-6, abs=1e-6)
    assert adamw_norm == pytest.approx(50.0, rel=1e-5, abs=1e-5)

    # Muon gradients remain completely un-attenuated at norm 0.5; AdamW gradients clip to norm 1.0.
    torch.testing.assert_close(muon_params[0].grad, orig_m0, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(muon_params[1].grad, orig_m1, rtol=1e-6, atol=1e-6)
    post_muon_sq = sum(float(p.grad.float().square().sum().item()) for p in muon_params if p.grad is not None)
    post_adamw_sq = sum(float(p.grad.float().square().sum().item()) for p in adamw_params if p.grad is not None)
    assert post_muon_sq**0.5 == pytest.approx(0.5, rel=1e-6, abs=1e-6)
    assert post_adamw_sq**0.5 == pytest.approx(1.0, abs=1e-5)
    assert float(img_w[0].item()) == pytest.approx(0.6, abs=1e-5)
    assert float(img_b[0].item()) == pytest.approx(0.8, abs=1e-5)

    # Also accepts torch.optim.Optimizer instances directly when Muon is available.
    if hasattr(torch.optim, "Muon"):
        muon_opt, adamw_opt = build_exposure_optimizers(model)
        img_w[0] = 30.0
        img_b[0] = 40.0
        mn2, an2 = clip_psfr_grad_norms(muon_opt, adamw_opt, max_norm=1.0)
        assert mn2 == pytest.approx(0.5, rel=1e-6, abs=1e-6)
        assert an2 == pytest.approx(50.0, rel=1e-5, abs=1e-5)

    # Invalid max_norm rejected.
    for bad_max in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_norm"):
            clip_psfr_grad_norms(muon_params, adamw_params, max_norm=bad_max)  # type: ignore[arg-type]

    # NaN or Inf in either pool raises RuntimeError even when max_norm == 0.0 (unbounded finite check).
    m0[0] = float("nan")
    with pytest.raises(RuntimeError):
        clip_psfr_grad_norms(muon_params, adamw_params, max_norm=1.0)
    m0[0] = 0.3
    img_w[0] = float("inf")
    with pytest.raises(RuntimeError):
        clip_psfr_grad_norms(muon_params, adamw_params, max_norm=0.0)


def test_psfr_wsd_and_cosine_schedule_closed_form_and_warning() -> None:
    import math

    assert PSFR_SCHEDULE_CHOICES == ("wsd", "cosine")
    lr = 2e-4
    lr_min = 2e-5
    total = 100

    warmup_steps, cooldown_start = psfr_schedule_bounds(
        total, schedule="wsd", warmup_fraction=0.05, cooldown_fraction=0.20
    )
    assert (warmup_steps, cooldown_start) == (5, 80)

    # 1. Warmup: steps 0..4 ramp linearly as lr * (s + 1) / 5 reaching 2e-4 at step 4.
    for s in range(5):
        val = psfr_schedule_lr(
            s, total, lr=lr, schedule="wsd", warmup_fraction=0.05, cooldown_fraction=0.20, min_lr_ratio=0.1
        )
        assert val == pytest.approx(lr * (s + 1) / 5.0, abs=1e-12, rel=0.0)

    # 2. Stable plateau: steps 5..79 (75 updates) hold exact peak lr = 2e-4 (atol=0).
    for s in range(5, 80):
        val = psfr_schedule_lr(
            s, total, lr=lr, schedule="wsd", warmup_fraction=0.05, cooldown_fraction=0.20, min_lr_ratio=0.1
        )
        assert val == lr

    # 3. WSD 1 - sqrt(tau) cooldown: steps 80..99 follow exact analytical formula ending at 2e-5.
    for s in range(80, 100):
        tau = (s - 80 + 1) / 20.0
        expected = lr_min + (lr - lr_min) * (1.0 - math.sqrt(tau))
        val = psfr_schedule_lr(
            s, total, lr=lr, schedule="wsd", warmup_fraction=0.05, cooldown_fraction=0.20, min_lr_ratio=0.1
        )
        assert abs(val - expected) <= 1e-10
    assert psfr_schedule_lr(99, total, lr=lr, schedule="wsd") == pytest.approx(lr_min, abs=1e-12, rel=0.0)

    # 4. Selecting cosine emits UserWarning and decays from warmup peak down to lr_min.
    with pytest.warns(UserWarning, match="wsd"):
        mode = validate_psfr_schedule("cosine", lr=lr)
    assert mode == "cosine"

    with pytest.warns(UserWarning, match="wsd"):
        c_end = psfr_schedule_lr(99, total, lr=lr, schedule="cosine")
    assert c_end == pytest.approx(lr_min, abs=1e-12, rel=0.0)
    c_warm = psfr_schedule_lr(4, total, lr=lr, schedule="cosine", warn_on_cosine=False)
    c_post = psfr_schedule_lr(5, total, lr=lr, schedule="cosine", warn_on_cosine=False)
    assert c_warm == pytest.approx(lr, abs=1e-12, rel=0.0)
    assert lr_min < c_post < lr

    # 5. set_all_lrs synchronizes Muon and both AdamW groups while preserving weight_decay == 0.0 on group 1.
    if hasattr(torch.optim, "Muon"):
        cfg = _mini_config(encoder_pairs=1, phase_depth=1, psf_depth=1)
        model = PSFReconstructionTransformer(torch.ones(32, 32), cfg)
        muon, adamw = build_exposure_optimizers(model, lr=lr, weight_decay=0.05)
        for s in (0, 25, 85, 99):
            step_lr = psfr_schedule_lr(s, total, lr=lr, schedule="wsd")
            set_all_lrs(step_lr, muon, adamw)
            assert muon.param_groups[0]["lr"] == pytest.approx(step_lr, abs=1e-12, rel=0.0)
            assert adamw.param_groups[0]["lr"] == pytest.approx(step_lr, abs=1e-12, rel=0.0)
            assert adamw.param_groups[1]["lr"] == pytest.approx(step_lr, abs=1e-12, rel=0.0)
            assert adamw.param_groups[0]["weight_decay"] == pytest.approx(0.05)
            assert adamw.param_groups[1]["weight_decay"] == 0.0

    # 6. Validation guards on invalid fractions, schedule names, and nonpositive total_updates.
    with pytest.raises(ValueError, match="schedule"):
        validate_psfr_schedule("linear")
    with pytest.raises(ValueError, match="warmup_fraction \\+ cooldown_fraction"):
        validate_psfr_schedule("wsd", warmup_fraction=0.6, cooldown_fraction=0.5)
    with pytest.raises(ValueError, match="total_updates"):
        psfr_schedule_lr(0, 0)


def test_pretrain_wind_tube_scaling_zero_leakage_and_command_delay_guard(tmp_path: Path) -> None:
    import json
    import numpy as np

    # Verify frozen-flow tube scaling 2 * d / (v_max * dt) and v_max == 0 -> T.
    cfg = _mini_config(frame_size=14, patch_grid=2, modes=4, command_tokens=2, dim=16, heads=2, encoder_pairs=2, stamp=4, fft_size=16)
    pupil = torch.ones(16, 16)
    pupil[:8, :8] = 0.0  # dark tile 0; tiles 1, 2, 3 lit
    model = PSFReconstructionTransformer(
        pupil, cfg, telemetry_adapters={"probe": TelemetryAdapter(2, cfg.dim)}
    )
    trainer = TubeMaskPretrainer(model)

    torch.manual_seed(42)
    frames = torch.randn(2, 6, 14, 14)
    commands = torch.randn(2, 6, 4)
    probe_vals = torch.randn(2, 4, 2)
    probe_times = torch.tensor([[0.0, 1.25, 3.5, 5.0]]).expand(2, -1)

    res = trainer(
        frames,
        [10.0, 0.0],
        dm_commands=commands,
        telemetry={"probe": (probe_vals, probe_times)},
        subaperture_pitch_m=0.02,
        cadence_s=0.002,
        mask_fraction=0.75,
        source_dropout=0.0,
        generator=torch.Generator().manual_seed(2),
    )
    # 2 * 0.02 / (0.002 * 10.0) = 2 frames; v_max = 0 -> full exposure 6 frames.
    assert res["mask"].tube_frames.tolist() == [2, 6]
    assert res["hidden_rows"]["dm"].shape[1] > 0
    assert res["hidden_rows"]["probe"].shape[1] > 0

    # Perturbing hidden targets (+100) must leave predictions bitwise identical while increasing losses.
    with torch.no_grad():
        changed_frames = frames.clone()
        patches = changed_frames.unfold(2, 7, 7).unfold(3, 7, 7)
        patches[
            torch.arange(2)[:, None],
            res["mask"].target_frames,
            res["mask"].target_patches // 2,
            res["mask"].target_patches % 2,
        ] += 100.0
        changed_cmds = commands.clone()
        changed_cmds[torch.arange(2)[:, None], res["hidden_rows"]["dm"]] += 100.0
        changed_probe = probe_vals.clone()
        changed_probe[torch.arange(2)[:, None], res["hidden_rows"]["probe"]] += 100.0
        other = trainer(
            changed_frames,
            [10.0, 0.0],
            dm_commands=changed_cmds,
            telemetry={"probe": (changed_probe, probe_times)},
            subaperture_pitch_m=0.02,
            cadence_s=0.002,
            mask_fraction=0.75,
            source_dropout=0.0,
            generator=torch.Generator().manual_seed(2),
        )
        torch.testing.assert_close(
            other["predicted_asinh_electrons"], res["predicted_asinh_electrons"], rtol=0, atol=0
        )
        for name in ("dm", "probe"):
            torch.testing.assert_close(
                other["telemetry_predictions"][name], res["telemetry_predictions"][name], rtol=0, atol=0
            )
            assert other["losses"][name] > res["losses"][name]
        assert other["losses"]["spots"] > res["losses"]["spots"]

    # Verify dm_command_time_ticks.npy 1-step (2 ms) delay check in ultimate_project.data.specula.
    exp_dir = tmp_path / "exp_ok"
    exp_dir.mkdir()
    t_steps = 5
    step_ns = 2_000_000
    ticks = np.arange(t_steps, dtype=np.int64) * step_ns + 10 * step_ns
    np.save(exp_dir / "dm_commands.npy", np.zeros((t_steps, 4), dtype=np.float32))
    np.save(exp_dir / "time_ticks.npy", ticks)
    np.save(exp_dir / "dm_command_time_ticks.npy", ticks - step_ns)
    (exp_dir / "meta.json").write_text(json.dumps({"applied_command_delay_steps": 1}))

    validate_command_timestamps(exp_dir, t_steps, 0.002, delay_steps=1)
    readings = exposure_readings(exp_dir, [], 4, t_steps, cadence_s=0.002, delay_steps=1)
    assert readings["dm"][0].shape == (t_steps, 4)

    # Zero-delay controller_commands timestamps must be rejected with ValueError.
    bad_dir = tmp_path / "exp_zero_delay"
    bad_dir.mkdir()
    np.save(bad_dir / "dm_commands.npy", np.zeros((t_steps, 4), dtype=np.float32))
    np.save(bad_dir / "time_ticks.npy", ticks)
    np.save(bad_dir / "dm_command_time_ticks.npy", ticks)
    with pytest.raises(ValueError, match="delay"):
        validate_command_timestamps(bad_dir, t_steps, 0.002, delay_steps=1)
    with pytest.raises(ValueError, match="delay"):
        exposure_readings(bad_dir, [], 4, t_steps, cadence_s=0.002, delay_steps=1)


def test_specula_data_readers_and_delay_validation(tmp_path: Path) -> None:
    import json
    import numpy as np

    step_ns = 2_000_000
    pupil = np.ones((16, 16), dtype=np.float32)
    pupil[:4, :4] = 0.0

    # Create two synthetic exposure directories (one with auxiliary telemetry, one without).
    exp0 = tmp_path / "exp0"
    exp1 = tmp_path / "exp1"
    exp0.mkdir()
    exp1.mkdir()

    ticks0 = np.arange(4, dtype=np.int64) * step_ns + 10 * step_ns
    frames0 = np.arange(4 * 14 * 14, dtype=np.float32).reshape(4, 14, 14)
    dm0 = np.array(
        [[3.0, 0.0, 4.0], [3.0, 0.0, 4.0], [3.0, 0.0, 4.0], [3.0, 0.0, 4.0]],
        dtype=np.float32,
    )
    probe0_vals = np.array([[2.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    probe0_times = np.array([0.5, 2.5], dtype=np.float32)

    np.save(exp0 / "pupil.npy", pupil)
    np.save(exp0 / "shwfs_frames.npy", frames0)
    np.save(exp0 / "dm_commands.npy", dm0)
    np.save(exp0 / "time_ticks.npy", ticks0)
    np.save(exp0 / "dm_command_time_ticks.npy", ticks0 - step_ns)
    (exp0 / "meta.json").write_text(json.dumps({"applied_command_delay_steps": 1}))
    np.savez(exp0 / "probe.npz", values=probe0_vals, frame_positions=probe0_times)

    ticks1 = np.arange(3, dtype=np.int64) * step_ns + 20 * step_ns
    frames1 = np.ones((3, 14, 14), dtype=np.float32)
    dm1 = np.array([[3.0, 0.0, 4.0], [3.0, 0.0, 4.0], [3.0, 0.0, 4.0]], dtype=np.float32)
    np.save(exp1 / "pupil.npy", pupil)
    np.save(exp1 / "shwfs_frames.npy", frames1)
    np.save(exp1 / "dm_commands.npy", dm1)
    np.save(exp1 / "time_ticks.npy", ticks1)
    np.save(exp1 / "dm_command_time_ticks.npy", ticks1 - step_ns)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("exposure_dir,max_wind_mps\nexp0,12.5\nexp1,\n")

    # Accepts both str and Path; falls back to default_wind when row value is blank.
    records = read_exposures(str(manifest), default_wind=8.0)
    assert records == [(exp0.resolve(), 12.5), (exp1.resolve(), 8.0)]

    # exposure_frames returns [1, T, H, W] float32 and rejects mismatched pupils / cadence.
    loaded_frames = exposure_frames(str(exp0), pupil, cadence_s=0.002)
    assert loaded_frames.shape == (1, 4, 14, 14)
    assert loaded_frames.dtype == torch.float32
    torch.testing.assert_close(loaded_frames[0], torch.from_numpy(frames0), rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="pupil"):
        exposure_frames(exp0, np.ones((16, 16), dtype=np.float32), cadence_s=0.002)
    with pytest.raises(ValueError, match="cadence"):
        exposure_frames(exp0, pupil, cadence_s=0.004)

    # exposure_readings loads DM + optional auxiliary npz and checks meta.json / delay.
    readings0 = exposure_readings(str(exp0), ["probe"], modes=3, frames=4, cadence_s=0.002, delay_steps=1)
    assert set(readings0) == {"dm", "probe"}
    assert readings0["dm"][1] is None
    np.testing.assert_allclose(readings0["probe"][0], probe0_vals)
    np.testing.assert_allclose(readings0["probe"][1], probe0_times)

    with pytest.raises(ValueError, match="applied_command_delay_steps"):
        validate_command_timestamps(exp0, 4, 0.002, delay_steps=2)
    with pytest.raises(ValueError, match="nonnegative"):
        validate_command_timestamps(exp0, 4, 0.002, delay_steps=-1)

    # training_scales computes per-feature float32 RMS with 1.0 fallback for zero columns.
    scales = training_scales(records, ["probe"], modes=3, cadence_s=0.002, delay_steps=1)
    assert scales["dm"].dtype == np.float32
    assert scales["probe"].dtype == np.float32
    np.testing.assert_allclose(scales["dm"], np.array([3.0, 1.0, 4.0], dtype=np.float32))
    np.testing.assert_allclose(scales["probe"], np.array([2.0, 1.0], dtype=np.float32))

    with pytest.raises(ValueError, match="No training readings"):
        training_scales(records, ["missing_sensor"], modes=3, cadence_s=0.002, delay_steps=1)

    # batch_tensor adds leading batch dimension in float32 on requested device.
    for dev in _available_devices():
        batched = batch_tensor(dm0, dev)
        assert batched.shape == (1, 4, 3)
        assert batched.dtype == torch.float32
        assert batched.device.type == torch.device(dev).type
        torch.testing.assert_close(batched.cpu()[0], torch.from_numpy(dm0), rtol=0.0, atol=0.0)

    # Manifest validation guards.
    bad_manifest = tmp_path / "bad_manifest.csv"
    bad_manifest.write_text("wrong_col,max_wind_mps\nexp0,5.0\n")
    with pytest.raises(ValueError, match="exposure_dir"):
        read_exposures(bad_manifest, default_wind=5.0)
    empty_manifest = tmp_path / "empty_manifest.csv"
    empty_manifest.write_text("exposure_dir,max_wind_mps\n")
    with pytest.raises(ValueError, match="Empty"):
        read_exposures(empty_manifest, default_wind=5.0)


def test_specula_disjoint_run_id_and_directory_split_validation(tmp_path: Path) -> None:
    import json

    win_a = tmp_path / "run42_w00"
    win_b = tmp_path / "run42_w01"
    win_c = tmp_path / "run99_w00"
    win_no_meta = tmp_path / "legacy_exp"
    for d in (win_a, win_b, win_c, win_no_meta):
        d.mkdir()

    (win_a / "meta.json").write_text(json.dumps({"run_id": "sim_0042", "window_index": 0}), encoding="utf-8")
    (win_b / "meta.json").write_text(json.dumps({"run_id": "sim_0042", "window_index": 1}), encoding="utf-8")
    (win_c / "meta.json").write_text(json.dumps({"run_id": "sim_0099", "window_index": 0}), encoding="utf-8")

    assert exposure_run_id(win_a) == "sim_0042"
    assert exposure_run_id(win_c) == "sim_0099"
    assert exposure_run_id(win_no_meta) is None

    train_manifest = tmp_path / "train.csv"
    val_bad_manifest = tmp_path / "val_bad.csv"
    val_ok_manifest = tmp_path / "val_ok.csv"
    train_manifest.write_text("exposure_dir,max_wind_mps\nrun42_w00,10.0\n", encoding="utf-8")
    val_bad_manifest.write_text("exposure_dir,max_wind_mps\nrun42_w01,10.0\n", encoding="utf-8")
    val_ok_manifest.write_text("exposure_dir,max_wind_mps\nrun99_w00,8.5\nlegacy_exp,8.5\n", encoding="utf-8")

    train_records = read_exposures(train_manifest)
    val_bad_records = read_exposures(val_bad_manifest)
    val_ok_records = read_exposures(val_ok_manifest)

    # Distinct 0.2 s directories sharing run_id == "sim_0042" fail fast with ValueError.
    with pytest.raises(ValueError, match="sim_0042"):
        validate_disjoint_exposure_splits(train_records, val_bad_records)

    # Duplicate directory path across manifests also fails fast with ValueError.
    with pytest.raises(ValueError, match="directory"):
        validate_disjoint_exposure_splits([(win_no_meta, 5.0)], [(win_no_meta, 5.0)])

    # Disjoint run_id manifests validate cleanly.
    validate_disjoint_exposure_splits(train_records, val_ok_records)

    # Invalid boolean/blank run_id rejected.
    bad_meta = tmp_path / "bad_meta"
    bad_meta.mkdir()
    (bad_meta / "meta.json").write_text(json.dumps({"run_id": "   "}), encoding="utf-8")
    with pytest.raises(ValueError, match="run_id"):
        exposure_run_id(bad_meta)


@pytest.mark.parametrize("device", _available_devices())
def test_pretrain_optimizer_muon_adamw_partition(device: str) -> None:
    torch.manual_seed(13)
    cfg = _mini_config(encoder_pairs=2, dim=16, heads=2)
    pupil = torch.ones(32, 32)
    adapter = TelemetryAdapter(3, cfg.dim)
    model = PSFReconstructionTransformer(
        pupil, cfg, telemetry_adapters={"probe": adapter}
    )
    trainer = TubeMaskPretrainer(model).to(device)

    muon_params, decay_params, no_decay_params = partition_pretrainer_parameters(trainer)
    muon_ids = {id(p) for p in muon_params}
    decay_ids = {id(p) for p in decay_params}
    no_decay_ids = {id(p) for p in no_decay_params}
    all_trainable_ids = {id(p) for p in trainer.parameters() if p.requires_grad}

    assert len(muon_params) == len(muon_ids)
    assert len(decay_params) == len(decay_ids)
    assert len(no_decay_params) == len(no_decay_ids)
    assert muon_ids.isdisjoint(decay_ids)
    assert muon_ids.isdisjoint(no_decay_ids)
    assert decay_ids.isdisjoint(no_decay_ids)
    assert (muon_ids | decay_ids | no_decay_ids) == all_trainable_ids

    for block in (
        *trainer.encoder.frame_blocks,
        *trainer.encoder.exchange_blocks,
        trainer.cross,
        trainer.source_heads["dm"].cross,
        trainer.source_heads["probe"].cross,
    ):
        for mod in block.modules():
            if isinstance(mod, torch.nn.Linear):
                assert id(mod.weight) in muon_ids
                if mod.bias is not None:
                    assert id(mod.bias) in no_decay_ids
            elif isinstance(mod, torch.nn.RMSNorm):
                assert id(mod.weight) in no_decay_ids

    for param in (
        trainer.encoder.spatial.patch_embed.proj.weight,
        trainer.encoder.spatial.pos_embed.proj.weight,
        trainer.encoder.spatial.command_proj.weight,
        trainer.encoder.telemetry_adapters["probe"].projection.weight,
        trainer.query_position.proj.weight,
        trainer.spot_pos_embed.proj.weight,
        trainer.readout[1].weight,
        trainer.source_heads["dm"].output[1].weight,
        trainer.source_heads["probe"].output[1].weight,
    ):
        assert id(param) in decay_ids

    for param in (
        trainer.encoder.spatial.pos_embed.pos_gain,
        trainer.encoder.spatial.command_ids,
        trainer.encoder.spatial.register_tokens,
        trainer.encoder.norm.weight,
        trainer.query_position.pos_gain,
        trainer.spot_pos_embed.pos_gain,
        trainer.spot_type,
        trainer.command_key_ids,
        trainer.context_type,
        trainer.readout[0].weight,
        trainer.readout[1].bias,
        trainer.source_heads["dm"].query,
        trainer.source_heads["dm"].output[0].weight,
        trainer.source_heads["dm"].output[1].bias,
        trainer.source_heads["probe"].query,
        trainer.source_heads["probe"].output[0].weight,
        trainer.source_heads["probe"].output[1].bias,
    ):
        assert id(param) in no_decay_ids

    if hasattr(torch.optim, "Muon"):
        muon, adamw = build_pretrainer_optimizers(trainer)
        assert len(muon.param_groups[0]["params"]) == len(muon_params)
        assert len(adamw.param_groups) == 2
        assert len(adamw.param_groups[0]["params"]) == len(decay_params)
        assert len(adamw.param_groups[1]["params"]) == len(no_decay_params)
        assert muon.param_groups[0]["lr"] == pytest.approx(2e-4)
        assert muon.param_groups[0]["momentum"] == pytest.approx(0.95)
        assert muon.param_groups[0]["nesterov"] is True
        assert muon.param_groups[0]["weight_decay"] == pytest.approx(0.05)
        assert muon.param_groups[0]["adjust_lr_fn"] == "match_rms_adamw"
        assert adamw.param_groups[0]["lr"] == pytest.approx(2e-4)
        assert adamw.param_groups[1]["lr"] == pytest.approx(2e-4)
        assert adamw.param_groups[0]["betas"] == (0.9, 0.95)
        assert adamw.param_groups[1]["betas"] == (0.9, 0.95)
        assert adamw.param_groups[0]["weight_decay"] == pytest.approx(0.05)
        assert adamw.param_groups[1]["weight_decay"] == pytest.approx(0.0)

        before_no_decay = [p.detach().clone() for p in no_decay_params]
        for p in decay_params + no_decay_params:
            p.grad = torch.zeros_like(p)
        adamw.step()
        for p, orig in zip(no_decay_params, before_no_decay, strict=True):
            torch.testing.assert_close(p, orig, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "import_order",
    [
        ("ultimate_project.models", "ultimate_project.optics", "ultimate_project.data", "ultimate_project.training"),
        ("ultimate_project.training", "ultimate_project.data", "ultimate_project.optics", "ultimate_project.models"),
    ],
)
def test_acyclic_zero_marimo_imports_and_single_frame_registry(import_order: tuple[str, ...]) -> None:
    script = (
        "import importlib, sys, torch; "
        "sys.modules['marimo'] = None; "
        f"mods = {import_order!r}; "
        "[importlib.import_module(m) for m in mods]; "
        "import ultimate_project.models as m; "
        "import ultimate_project.optics as op; "
        "expected = ('ExposureConfig', 'ExposureMemory', 'FieldPSFDecoder', 'PSFReconstructionTransformer', 'TelemetryAdapter', 'TubeMaskPretrainer', 'VeranFieldPSFDecoder'); "
        "assert all(hasattr(m, name) for name in expected), expected; "
        "assert hasattr(op, 'SpectralFilter') and hasattr(op, 'integrated_polychromatic_on_axis_psf'); "
        "assert m.MODEL_CHOICES == ('vit', 'unet'), m.MODEL_CHOICES; "
        "cfg = m.ExposureConfig(frame_size=14, patch_grid=2, modes=3, command_tokens=2, dim=16, heads=2, encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=4, fft_size=16); "
        "model = m.PSFReconstructionTransformer(torch.ones(8, 8), cfg).eval(); "
        "q = torch.tensor([[[0.0, 0.0, 1250.0]]]); "
        "out = model(torch.rand(1, 2, 14, 14), torch.randn(1, 2, 3), q); "
        "loss = model.on_axis_consistency(out, q); "
        "assert torch.isfinite(loss)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_attention_schedule_traces_depths_1_3_12_interleaved_and_omega() -> None:
    default_cfg = ExposureConfig()
    assert (
        default_cfg.encoder_pairs,
        default_cfg.dim,
        default_cfg.heads,
        default_cfg.phase_depth,
        default_cfg.psf_depth,
    ) == (12, 144, 6, 3, 3)
    assert {"spatial_depth", "temporal_depth", "pool_grid", "step_ns"}.isdisjoint(
        f.name for f in fields(default_cfg)
    )
    assert MODEL_CHOICES == ("vit", "unet")

    small = replace(
        default_cfg,
        frame_size=14,
        patch_grid=2,
        modes=3,
        command_tokens=2,
        dim=16,
        heads=2,
        phase_depth=1,
        frame_chunk=3,
        stamp=4,
        fft_size=16,
    )
    expected_register_stages = {1: (), 3: (2,), 12: (2, 6, 10)}
    for mode in ("interleaved", "omega"):
        for pairs in (1, 3, 12):
            cfg = replace(small, encoder_attention=mode, encoder_pairs=pairs)
            model = PSFReconstructionTransformer(torch.ones(8, 8), cfg).eval()
            calls: list[tuple[int, int]] = []

            def _record(block: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                calls.append(tuple(inputs[0].shape[:2]))

            hooks = [
                block.register_forward_pre_hook(_record)
                for block in model.encoder.modules()
                if isinstance(block, ViT5Block)
            ]
            try:
                with torch.no_grad():
                    memory = model.encode(torch.zeros(1, 3, 14, 14), torch.zeros(1, 3, 3))
            finally:
                for hook in hooks:
                    hook.remove()

            # Four lit subapertures, two command tokens, and four registers per frame.
            expected: list[tuple[int, int]] = []
            for stage in range(1, pairs + 1):
                registers_only = mode == "omega" and stage in expected_register_stages[pairs]
                expected.extend([(3, 10), (1, 12 if registers_only else 30)])
            assert calls == expected, (mode, pairs, calls)
            assert memory.subapertures.shape == (1, 3, 4, 16)
            assert memory.commands.shape == (1, 3, 2, 16)


def test_dev_notebook_cells_and_package_parity() -> None:
    dev_path = REPO_ROOT / "dev.py"
    if not dev_path.is_file():
        pytest.skip("local gitignored dev.py notebook not present")
    dev_source = dev_path.read_text(encoding="utf-8")
    assert "spec_from_file_location" not in dev_source
    assert "class PSFReconstructionTransformer" not in dev_source
    assert "class TubeMaskPretrainer" not in dev_source

    outputs, defs = run_dev_notebook()
    for name in (
        "exposure_check",
        "interleaved_attention_check",
        "omega_attention_check",
        "wind_pretraining_check",
    ):
        assert name in defs, f"Missing {name} from dev.py definitions"
        assert defs[name] in outputs, f"{name} has no corresponding cell output"

    science = defs["exposure_check"]
    assert science["both heads received gradients"] is True
    assert abs(science["pinhole stamp flux"] - 1 / 64) < 1e-7

    pupil = torch.ones(32, 32)
    pupil[:8, :8] = 0.0

    cfg_pkg = _mini_config(encoder_pairs=2, phase_depth=1, psf_depth=1, stamp=8, fft_size=64)
    assert ExposureConfig().num_registers == 4
    assert cfg_pkg.num_registers == 4
    cfg_dev = defs["ExposureConfig"](
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=16,
        heads=2,
        encoder_pairs=2,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=4,
        stamp=8,
        fft_size=64,
        encoder_attention="interleaved",
    )

    torch.manual_seed(123)
    pkg_model = PSFReconstructionTransformer(
        pupil, cfg_pkg, telemetry_adapters={"probe": TelemetryAdapter(3, cfg_pkg.dim, target_scale=[1.5, 2.5, 3.5])}
    ).eval()
    pkg_pretrainer = TubeMaskPretrainer(pkg_model, command_scale=2.0).eval()

    torch.manual_seed(123)
    dev_model = defs["PSFReconstructionTransformer"](
        pupil, cfg_dev, telemetry_adapters={"probe": defs["TelemetryAdapter"](3, cfg_dev.dim, target_scale=[1.5, 2.5, 3.5])}
    ).eval()
    dev_pretrainer = defs["TubeMaskPretrainer"](dev_model, command_scale=2.0).eval()

    # Exact state_dict key, shape, and bitwise value parity for both models.
    for sd_pkg, sd_dev in (
        (pkg_model.state_dict(), dev_model.state_dict()),
        (pkg_pretrainer.state_dict(), dev_pretrainer.state_dict()),
    ):
        assert list(sd_pkg.keys()) == list(sd_dev.keys())
        for key in sd_pkg:
            assert sd_pkg[key].shape == sd_dev[key].shape
            torch.testing.assert_close(sd_pkg[key], sd_dev[key], rtol=0.0, atol=0.0)

    torch.manual_seed(77)
    frames = torch.rand(2, 4, 28, 28)
    commands = torch.randn(2, 4, cfg_pkg.modes)
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [5.0, -4.0, 2200.0]]]).expand(2, -1, -1)
    aux = {"probe": (torch.randn(2, 3, 3), torch.tensor([[0.5, 1.5, 3.0]]).expand(2, -1))}
    target_phase = torch.randn(2, 4, 32, 32) * pupil
    target_stamp = torch.full((2, 2, 8, 8), 0.8 / 64.0)

    with torch.no_grad():
        out_pkg = pkg_model(frames, commands, queries, telemetry=aux)
        out_dev = dev_model(frames, commands, queries, telemetry=aux)
        torch.testing.assert_close(out_pkg["phase_j_rad"], out_dev["phase_j_rad"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_pkg["psf"], out_dev["psf"], rtol=0.0, atol=0.0)

        cons_pkg = pkg_model.on_axis_consistency(out_pkg, queries)
        cons_dev = dev_model.on_axis_consistency(out_dev, queries)
        torch.testing.assert_close(cons_pkg, cons_dev, rtol=0.0, atol=0.0)

        losses_pkg = supervised_losses(out_pkg, target_phase, target_stamp, pkg_model.pupil, phase_rms=1.5)
        losses_dev = defs["supervised_losses"](out_dev, target_phase, target_stamp, dev_model.pupil, phase_rms=1.5)
        for lp, ld in zip(losses_pkg, losses_dev, strict=True):
            torch.testing.assert_close(lp, ld, rtol=0.0, atol=0.0)

        pre_pkg = pkg_pretrainer(
            frames,
            [10.0, 0.0],
            dm_commands=commands,
            telemetry=aux,
            subaperture_pitch_m=0.02,
            cadence_s=0.002,
            mask_fraction=0.5,
            source_dropout=0.0,
            generator=torch.Generator().manual_seed(17),
        )
        pre_dev = dev_pretrainer(
            frames,
            [10.0, 0.0],
            dm_commands=commands,
            telemetry=aux,
            subaperture_pitch_m=0.02,
            cadence_s=0.002,
            mask_fraction=0.5,
            source_dropout=0.0,
            generator=torch.Generator().manual_seed(17),
        )
        torch.testing.assert_close(pre_pkg["loss"], pre_dev["loss"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            pre_pkg["predicted_asinh_electrons"], pre_dev["predicted_asinh_electrons"], rtol=0.0, atol=0.0
        )
        for name in pre_pkg["telemetry_predictions"]:
            torch.testing.assert_close(
                pre_pkg["telemetry_predictions"][name], pre_dev["telemetry_predictions"][name], rtol=0.0, atol=0.0
            )


def test_cli_psfr_pretrain_and_profile_cpu_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    import math
    import numpy as np

    from ultimate_project.cli import main as cli_main

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop PSFR CLI smoke tests")

    # 1. ultimate-project psfr pretrain: 1-epoch CPU run + --resume to epoch 2 (with 4 lit tiles for speed).
    exp_dir = tmp_path / "exp0"
    exp_dir.mkdir()
    t_steps = 4
    step_ns = 2_000_000
    pupil = np.zeros((256, 256), dtype=np.float32)
    pupil[0:16, 0:16] = 1.0  # 2x2 = 4 illuminated 8x8 subapertures
    rng = np.random.default_rng(7)
    frames = rng.uniform(0.0, 10.0, size=(t_steps, 224, 224)).astype(np.float32)
    commands = rng.normal(0.0, 0.5, size=(t_steps, 702)).astype(np.float32)
    ticks = np.arange(t_steps, dtype=np.int64) * step_ns + 10 * step_ns

    np.save(exp_dir / "pupil.npy", pupil)
    np.save(exp_dir / "shwfs_frames.npy", frames)
    np.save(exp_dir / "dm_commands.npy", commands)
    np.save(exp_dir / "time_ticks.npy", ticks)
    np.save(exp_dir / "dm_command_time_ticks.npy", ticks - step_ns)
    (exp_dir / "meta.json").write_text(json.dumps({"applied_command_delay_steps": 1}))

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("exposure_dir,max_wind_mps\nexp0,10.0\n")
    ckpt = tmp_path / "pretrain.pt"

    base_args = [
        "psfr",
        "pretrain",
        str(manifest),
        "--checkpoint",
        str(ckpt),
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--device",
        "cpu",
    ]
    assert cli_main(base_args + ["--epochs", "1"]) == 0
    out1 = capsys.readouterr().out
    assert "Epoch 1 masked reconstruction MSE:" in out1
    saved1 = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert saved1["epoch"] == 1
    assert set(saved1["optimizers"]) == {"muon", "adamw"}

    assert cli_main(base_args + ["--epochs", "2", "--resume"]) == 0
    out2 = capsys.readouterr().out
    assert "Epoch 2 masked reconstruction MSE:" in out2
    saved2 = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert saved2["epoch"] == 2
    assert set(saved2["optimizers"]) == {"muon", "adamw"}
    assert len(saved2["optimizers"]["adamw"]["param_groups"]) == 2

    # Legacy single-optimizer checkpoint must fail fast on --resume.
    legacy_ckpt = tmp_path / "legacy.pt"
    legacy_state = dict(saved2)
    legacy_state.pop("optimizers")
    legacy_state["optimizer"] = {}
    torch.save(legacy_state, legacy_ckpt)
    with pytest.raises(ValueError, match="optimizers"):
        cli_main(base_args[:3] + ["--checkpoint", str(legacy_ckpt)] + base_args[5:] + ["--epochs", "3", "--resume"])

    # Legacy 1-group AdamW checkpoint must also fail fast on --resume.
    one_group_ckpt = tmp_path / "legacy_one_group.pt"
    one_group_state = dict(saved2)
    one_group_adamw = dict(saved2["optimizers"]["adamw"])
    one_group_adamw["param_groups"] = [saved2["optimizers"]["adamw"]["param_groups"][0]]
    one_group_state["optimizers"] = {"muon": saved2["optimizers"]["muon"], "adamw": one_group_adamw}
    torch.save(one_group_state, one_group_ckpt)
    with pytest.raises(ValueError, match="2 parameter groups"):
        cli_main(base_args[:3] + ["--checkpoint", str(one_group_ckpt)] + base_args[5:] + ["--epochs", "3", "--resume"])

    # Selecting --schedule cosine emits UserWarning and completes cleanly.
    cos_ckpt = tmp_path / "cosine.pt"
    with pytest.warns(UserWarning, match="wsd"):
        assert (
            cli_main(
                base_args[:3]
                + ["--checkpoint", str(cos_ckpt)]
                + base_args[5:]
                + ["--epochs", "2", "--schedule", "cosine"]
            )
            == 0
        )
    capsys.readouterr()

    # 2. ultimate-project psfr profile --cpu-smoke --steps 1 --consistency
    assert (
        cli_main(
            [
                "psfr",
                "profile",
                "--cpu-smoke",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--steps",
                "1",
                "--consistency",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["optimizer"] == "Muon + AdamW"
    assert report["consistency"] is True
    assert report["steps"] == 1
    assert report["num_registers"] == 4
    assert report["illuminated_subapertures"] == 16
    assert math.isfinite(report["last_loss"])
    assert math.isfinite(report["last_muon_grad_norm"])
    assert math.isfinite(report["last_adamw_grad_norm"])
    assert report["last_grad_norm"] == pytest.approx(
        math.hypot(report["last_muon_grad_norm"], report["last_adamw_grad_norm"]),
        rel=1e-6,
        abs=1e-7,
    )


def _ddp_pretrain_worker(rank: int, world_size: int, port: int, args_dict: dict[str, object]) -> None:
    import os
    from types import SimpleNamespace

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    try:
        run_psfr_pretrain(SimpleNamespace(**args_dict))
    finally:
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


@pytest.mark.parametrize("device", _available_devices())
def test_pretrain_tail_window_scaling_wsd_stable_best_and_mps_bf16(
    tmp_path: Path, device: str
) -> None:
    from unittest.mock import patch
    from ultimate_project.cli import parse_args

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop PSFR pretraining tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0  # 4 illuminated 8x8 subapertures

    # Build 5 training exposures (run_id sim_train_0..4) and 2 validation exposures (sim_val_0..1).
    train_rows = ["exposure_dir,max_wind_mps"]
    for idx in range(5):
        name = f"train_{idx}"
        _write_mini_specula_exposure(
            tmp_path / name,
            pupil,
            seed=100 + idx,
            run_id=f"sim_train_{idx}",
            with_probe=(idx % 2 == 0),
        )
        train_rows.append(f"{name},10.0")
    train_manifest = tmp_path / "train.csv"
    train_manifest.write_text("\n".join(train_rows) + "\n", encoding="utf-8")

    val_rows = ["exposure_dir,max_wind_mps"]
    for idx in range(2):
        name = f"val_{idx}"
        _write_mini_specula_exposure(
            tmp_path / name,
            pupil,
            seed=200 + idx,
            run_id=f"sim_val_{idx}",
            with_probe=True,
        )
        val_rows.append(f"{name},8.0")
    val_manifest = tmp_path / "val.csv"
    val_manifest.write_text("\n".join(val_rows) + "\n", encoding="utf-8")

    # 1. Fail-fast rejection when val_manifest shares a SPECULA run_id with train_manifest.
    leaked_dir = tmp_path / "val_leaked"
    _write_mini_specula_exposure(leaked_dir, pupil, seed=333, run_id="sim_train_2", with_probe=True)
    leaked_manifest = tmp_path / "val_leaked.csv"
    leaked_manifest.write_text("exposure_dir,max_wind_mps\nval_leaked,8.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sim_train_2"):
        run_psfr_pretrain(
            parse_args(
                [
                    "psfr",
                    "pretrain",
                    str(train_manifest),
                    "--val-manifest",
                    str(leaked_manifest),
                    "--checkpoint",
                    str(tmp_path / "nope.pt"),
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--telemetry-source",
                    "probe",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--device",
                    device,
                ]
            )
        )

    # 2. Exact analytical tail-window gradient scaling on CPU (FP32 exactness without BF16 rounding):
    # With 5 exposures and --grad-accum 2, windows are [0,1], [2,3], and tail [4] (k_window == 1).
    if device == "cpu":
        captured_tail_grads: dict[int, list[torch.Tensor]] = {}
        real_clip = clip_psfr_grad_norms
        call_counter = {"step": 0}

        def _spy_clip(m_pool, a_pool, max_norm=1.0):
            idx = call_counter["step"]
            call_counter["step"] += 1
            if idx == 2:  # 3rd window = 1-exposure tail window
                m_list = [p.grad.detach().clone() if p.grad is not None else torch.empty(0) for pg in m_pool.param_groups for p in pg["params"]]
                a_list = [p.grad.detach().clone() if p.grad is not None else torch.empty(0) for pg in a_pool.param_groups for p in pg["params"]]
                captured_tail_grads[idx] = m_list + a_list
            return real_clip(m_pool, a_pool, max_norm=max_norm)

        ckpt_tail = tmp_path / "tail_check.pt"
        # Use lr=0-equivalent tiny lr so weights stay nearly identical? Even better: save weights right before window 2!
        pre_tail_state: dict[str, object] = {}

        def _spy_clip_and_state(m_pool, a_pool, max_norm=1.0):
            idx = call_counter["step"]
            call_counter["step"] += 1
            m_params = [p for pg in m_pool.param_groups for p in pg["params"]]
            a_params = [p for pg in a_pool.param_groups for p in pg["params"]]
            if idx == 2:
                pre_tail_state["params"] = [p.detach().clone() for p in m_params + a_params]
                pre_tail_state["grads"] = [
                    p.grad.detach().clone() if p.grad is not None else None for p in m_params + a_params
                ]
            return real_clip(m_pool, a_pool, max_norm=max_norm)

        with patch("ultimate_project.training.psfr_runners.clip_psfr_grad_norms", side_effect=_spy_clip_and_state):
            state_tail = run_psfr_pretrain(
                parse_args(
                    [
                        "psfr",
                        "pretrain",
                        str(train_manifest),
                        "--checkpoint",
                        str(ckpt_tail),
                        "--subaperture-pitch-m",
                        "0.24757",
                        "--dim",
                        "16",
                        "--heads",
                        "2",
                        "--encoder-pairs",
                        "1",
                        "--max-targets",
                        "4",
                        "--grad-accum",
                        "2",
                        "--clip-grad",
                        "0.0",
                        "--epochs",
                        "1",
                        "--seed",
                        "19",
                        "--device",
                        "cpu",
                    ]
                )
            )
        assert call_counter["step"] == 3  # 2 + 2 + 1 exposures -> 3 updates

        # Reproduce the exact standalone 1-exposure pass on exposure order[4] from the exact pre-tail weights!
        order0 = torch.randperm(5, generator=torch.Generator().manual_seed(19)).tolist()
        tail_exp_idx = order0[4]
        records_all = read_exposures(train_manifest)
        scales_all = training_scales(records_all, [], 702, cadence_s=0.002, delay_steps=1)
        cfg_ref = ExposureConfig(dim=16, heads=2, encoder_pairs=1)
        ref_trainer = TubeMaskPretrainer(
            PSFReconstructionTransformer(pupil.numpy(), cfg_ref),
            command_scale=scales_all["dm"],
        ).train()
        ref_m, ref_d, ref_nd = partition_pretrainer_parameters(ref_trainer)
        for p_ref, p_saved in zip(ref_m + ref_d + ref_nd, pre_tail_state["params"], strict=True):  # type: ignore[arg-type]
            p_ref.data.copy_(p_saved)
        from ultimate_project.data.specula import fold_sample_seed

        t_path, t_speed = records_all[tail_exp_idx]
        t_frames = exposure_frames(t_path, pupil.numpy(), 0.002)
        t_dm = batch_tensor(exposure_readings(t_path, [], 702, 4)["dm"][0], "cpu")
        ref_gen = torch.Generator(device="cpu").manual_seed(fold_sample_seed(19, 0, tail_exp_idx))
        ref_out = ref_trainer(
            t_frames,
            t_speed,
            dm_commands=t_dm,
            source_dropout=0.15,
            subaperture_pitch_m=0.24757,
            cadence_s=0.002,
            mask_fraction=0.75,
            max_targets=4,
            generator=ref_gen,
        )
        ref_out["loss"].backward()  # Standalone grad_accum == 1 (divisor 1.0, NOT 2.0!)
        for p_ref, g_tail in zip(ref_m + ref_d + ref_nd, pre_tail_state["grads"], strict=True):  # type: ignore[arg-type]
            if g_tail is None:
                assert p_ref.grad is None
            else:
                assert p_ref.grad is not None
                torch.testing.assert_close(g_tail, p_ref.grad, rtol=1e-6, atol=1e-6)
        del state_tail

    # 3. End-to-end WSD run on `device` (CPU FP32 and MPS BF16) with --val-manifest, .stable.pt, .best.pt,
    #    and bitwise --resume equivalence on CPU.
    ckpt_full = tmp_path / f"wsd_{device}.pt"
    stable_ckpt = companion_checkpoint_path(ckpt_full, "stable")
    best_ckpt = companion_checkpoint_path(ckpt_full, "best")
    wsd_args = [
        "psfr",
        "pretrain",
        str(train_manifest),
        "--val-manifest",
        str(val_manifest),
        "--checkpoint",
        str(ckpt_full),
        "--subaperture-pitch-m",
        "0.24757",
        "--telemetry-source",
        "probe",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--grad-accum",
        "5",
        "--schedule",
        "wsd",
        "--warmup-fraction",
        "0.2",
        "--cooldown-fraction",
        "0.2",
        "--epochs",
        "5",
        "--seed",
        "29",
        "--device",
        device,
    ]
    final_state = run_psfr_pretrain(parse_args(wsd_args))
    assert ckpt_full.exists()
    assert stable_ckpt.exists()
    assert best_ckpt.exists()
    loaded_stable = torch.load(stable_ckpt, map_location="cpu", weights_only=True)
    assert loaded_stable["global_step"] == 4  # Right before 5th (cooldown) update!
    assert final_state["global_step"] == 5
    assert math.isfinite(final_state["best_val_loss"])

    if device == "cpu":
        # Verify 3-epoch run + --resume to 5 epochs matches uninterrupted 5-epoch run bitwise!
        ckpt_split = tmp_path / "wsd_split.pt"
        split_base = wsd_args[:5] + ["--checkpoint", str(ckpt_split)] + wsd_args[7:-6] + ["--seed", "29", "--device", "cpu"]
        run_psfr_pretrain(parse_args(split_base + ["--epochs", "3", "--warmup-fraction", "0.0", "--cooldown-fraction", "0.0"]))
        resumed_state = run_psfr_pretrain(
            parse_args(split_base + ["--epochs", "5", "--warmup-fraction", "0.0", "--cooldown-fraction", "0.0", "--resume"])
        )
        ckpt_uninterrupted = tmp_path / "wsd_uninterrupted.pt"
        uninterrupted_state = run_psfr_pretrain(
            parse_args(
                wsd_args[:5]
                + ["--checkpoint", str(ckpt_uninterrupted)]
                + wsd_args[7:-6]
                + ["--epochs", "5", "--warmup-fraction", "0.0", "--cooldown-fraction", "0.0", "--seed", "29", "--device", "cpu"]
            )
        )
        for key, tensor in resumed_state["pretrainer"].items():
            torch.testing.assert_close(tensor, uninterrupted_state["pretrainer"][key], rtol=0.0, atol=0.0)


@pytest.mark.ddp
def test_pretrain_two_rank_gloo_ddp_with_sparse_optional_telemetry(tmp_path: Path) -> None:
    import socket
    import torch.multiprocessing as mp

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop DDP pretraining tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0

    # 3 train exposures (uneven across world_size=2!) where only train_0 has probe.npz, plus source_dropout=0.5.
    for idx in range(3):
        _write_mini_specula_exposure(
            tmp_path / f"ddp_train_{idx}",
            pupil,
            seed=400 + idx,
            run_id=f"ddp_train_run_{idx}",
            with_probe=(idx == 0),
        )
    _write_mini_specula_exposure(
        tmp_path / "ddp_val_0",
        pupil,
        seed=500,
        run_id="ddp_val_run_0",
        with_probe=True,
    )
    train_csv = tmp_path / "ddp_train.csv"
    val_csv = tmp_path / "ddp_val.csv"
    train_csv.write_text(
        "exposure_dir,max_wind_mps\nddp_train_0,10.0\nddp_train_1,12.0\nddp_train_2,8.0\n",
        encoding="utf-8",
    )
    val_csv.write_text("exposure_dir,max_wind_mps\nddp_val_0,9.0\n", encoding="utf-8")
    ckpt = tmp_path / "ddp_pretrain.pt"

    port = _require_loopback_tcp_port()

    args_dict: dict[str, object] = dict(
        manifest=train_csv,
        val_manifest=val_csv,
        checkpoint=ckpt,
        encoder_attention="omega",
        max_wind_mps=None,
        subaperture_pitch_m=0.24757,
        cadence_s=0.002,
        command_delay_steps=1,
        mask_fraction=0.75,
        source_dropout=0.5,
        telemetry_source=["probe"],
        max_targets=4,
        dim=16,
        heads=2,
        encoder_pairs=1,
        epochs=2,
        lr=2e-4,
        weight_decay=0.05,
        clip_grad=1.0,
        grad_accum=2,
        schedule="wsd",
        warmup_fraction=0.0,
        cooldown_fraction=0.5,
        min_lr_ratio=0.1,
        seed=19,
        device="cpu",
        resume=False,
    )
    mp.spawn(_ddp_pretrain_worker, args=(2, port, args_dict), nprocs=2, join=True)

    assert ckpt.exists()
    assert companion_checkpoint_path(ckpt, "stable").exists()
    assert companion_checkpoint_path(ckpt, "best").exists()
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert saved["epoch"] == 2
    assert len(saved["optimizers"]["adamw"]["param_groups"]) == 2


@pytest.mark.parametrize("device", _available_devices())
def test_asymmetric_decoder_dim_and_psf_use_commands_ablation(device: str) -> None:
    from ultimate_project.models.psfr import AsymmetricPhaseCrossBlock

    # 1. Config validation guards.
    assert ExposureConfig().effective_decoder_dim == 144
    assert ExposureConfig().psf_use_commands is True
    for bad_kwargs in (
        {"decoder_dim": 0},
        {"decoder_dim": -16},
        {"decoder_dim": True},
        {"decoder_dim": 18, "heads": 2, "dim": 24},  # 18 not divisible by 4 * 2 == 8
        {"psf_use_commands": 1},  # type: ignore[dict-item]
    ):
        with pytest.raises(ValueError):
            _mini_config(**bad_kwargs)

    # 2. Explicit decoder_dim == dim matches default decoder_dim=None bitwise (state_dict & outputs).
    pupil = torch.ones(32, 32)
    pupil[:8, :8] = 0.0
    cfg_default = _mini_config(dim=24, heads=2, encoder_pairs=1, phase_depth=2, psf_depth=2)
    cfg_same = _mini_config(dim=24, decoder_dim=24, heads=2, encoder_pairs=1, phase_depth=2, psf_depth=2)
    torch.manual_seed(71)
    model_default = PSFReconstructionTransformer(pupil, cfg_default).to(device).eval()
    torch.manual_seed(71)
    model_same = PSFReconstructionTransformer(pupil, cfg_same).to(device).eval()
    assert all(isinstance(blk, ViT5Block) for blk in model_same.phase_decoder.blocks)
    assert list(model_default.state_dict().keys()) == list(model_same.state_dict().keys())
    for key, val in model_default.state_dict().items():
        torch.testing.assert_close(val, model_same.state_dict()[key], rtol=0.0, atol=0.0)

    # 3. Asymmetric encoder dim=24 -> decoder_dim=16 with rectangular Muon K/V projections.
    cfg_asym = _mini_config(dim=24, decoder_dim=16, heads=2, encoder_pairs=1, phase_depth=2, psf_depth=2)
    torch.manual_seed(73)
    adapter = TelemetryAdapter(3, cfg_asym.dim)
    model_asym = PSFReconstructionTransformer(
        pupil, cfg_asym, telemetry_adapters={"probe": adapter}
    ).to(device).train()

    for blk in model_asym.phase_decoder.blocks:
        assert isinstance(blk, AsymmetricPhaseCrossBlock)
        assert blk.norm_kv.weight.shape == (24,)
        assert blk.norm1.weight.shape == (16,)
        assert blk.attn.q_proj.weight.shape == (16, 16)
        assert blk.attn.k_proj.weight.shape == (16, 24)
        assert blk.attn.v_proj.weight.shape == (16, 24)
        assert blk.attn.proj.weight.shape == (16, 16)
    for blk in model_asym.psf_decoder.blocks:
        assert blk.norm_kv.weight.shape == (24,)
        assert blk.norm_q.weight.shape == (16,)
        assert blk.cross.q_proj.weight.shape == (16, 16)
        assert blk.cross.k_proj.weight.shape == (16, 24)
        assert blk.cross.v_proj.weight.shape == (16, 24)
        assert blk.cross.proj.weight.shape == (16, 16)

    muon_params, decay_params, no_decay_params = partition_exposure_parameters(model_asym)
    muon_ids = {id(p) for p in muon_params}
    decay_ids = {id(p) for p in decay_params}
    no_decay_ids = {id(p) for p in no_decay_params}
    trainable_ids = {id(p) for p in model_asym.parameters() if p.requires_grad}
    assert (muon_ids | decay_ids | no_decay_ids) == trainable_ids
    assert muon_ids.isdisjoint(decay_ids) and muon_ids.isdisjoint(no_decay_ids) and decay_ids.isdisjoint(no_decay_ids)
    for blk in (*model_asym.phase_decoder.blocks, *model_asym.psf_decoder.blocks):
        attn = blk.attn if hasattr(blk, "attn") else blk.cross
        assert id(attn.k_proj.weight) in muon_ids
        assert id(attn.v_proj.weight) in muon_ids

    frames = torch.rand(2, 3, 28, 28, device=device)
    commands = torch.randn(2, 3, cfg_asym.modes, device=device)
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [5.0, -4.0, 2200.0]]], device=device).expand(2, -1, -1)
    aux = {"probe": (torch.randn(2, 2, 3, device=device), torch.tensor([[0.5, 2.0]], device=device).expand(2, -1))}
    target_phase = torch.randn(2, 3, 32, 32, device=device) * model_asym.pupil
    target_stamp = torch.full((2, 2, 8, 8), 0.75 / 64.0, device=device)

    use_bf16 = device == "mps"
    with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
        mem_asym = model_asym.encode(frames, commands, telemetry=aux)
        assert mem_asym.subapertures.shape == (2, 3, 15, 24)
        assert mem_asym.commands.shape == (2, 3, cfg_asym.command_tokens, 24)
        assert mem_asym.context is not None and mem_asym.context.shape == (2, 2, 24)
        out_asym = {
            "psf": model_asym.psf_decoder(mem_asym, queries),
            "phase_j_rad": model_asym.decode_phase(mem_asym),
        }
    loss_asym = sum(supervised_losses(out_asym, target_phase, target_stamp, model_asym.pupil))
    loss_asym.backward()
    for name, p in model_asym.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), f"Missing/nonfinite grad on {name}"

    if hasattr(torch.optim, "Muon"):
        muon_opt, adamw_opt = build_exposure_optimizers(model_asym)
        clip_psfr_grad_norms(muon_opt, adamw_opt, max_norm=1.0)
        muon_opt.step()
        adamw_opt.step()

    # 4. psf_use_commands=False omits command_key_ids with zero unused parameters, while
    #    zeroed-command mode (psf_use_commands=True) keeps all command slots active.
    cfg_no_cmd = _mini_config(
        dim=24, decoder_dim=16, heads=2, encoder_pairs=1, phase_depth=1, psf_depth=1, psf_use_commands=False
    )
    model_no_cmd = PSFReconstructionTransformer(pupil, cfg_no_cmd).to(device).train()
    assert model_no_cmd.psf_decoder.command_key_ids is None
    assert "psf_decoder.command_key_ids" not in model_no_cmd.state_dict()

    with torch.no_grad():
        mem_nc = model_no_cmd.encode(frames, commands)
        psf_nc_a = model_no_cmd.psf_decoder(mem_nc, queries)
        mem_nc_pert = ExposureMemory(
            mem_nc.subapertures,
            mem_nc.commands + 10.0,
            mem_nc.patch_ids,
            mem_nc.context,
        )
        psf_nc_b = model_no_cmd.psf_decoder(mem_nc_pert, queries)
        torch.testing.assert_close(psf_nc_a, psf_nc_b, rtol=0.0, atol=0.0)

    out_nc = model_no_cmd(frames, commands, queries)
    sum(supervised_losses(out_nc, target_phase, target_stamp, model_no_cmd.pupil)).backward()
    for name, p in model_no_cmd.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), f"Unused parameter {name} under psf_use_commands=False"

    # Zeroed-command mode retains [B, T, command_tokens, dim] slots and learned key-slot gradients.
    model_zero_mode = PSFReconstructionTransformer(pupil, cfg_default).to(device).train()
    zero_cmds = torch.zeros_like(commands)
    mem_zero = model_zero_mode.encode(frames, zero_cmds)
    assert mem_zero.commands.shape == (2, 3, cfg_default.command_tokens, cfg_default.dim)
    out_zero = {
        "psf": model_zero_mode.psf_decoder(mem_zero, queries),
        "phase_j_rad": model_zero_mode.decode_phase(mem_zero),
    }
    sum(supervised_losses(out_zero, target_phase, target_stamp, model_zero_mode.pupil)).backward()
    assert model_zero_mode.psf_decoder.command_key_ids is not None
    assert model_zero_mode.psf_decoder.command_key_ids.grad is not None
    assert model_zero_mode.psf_decoder.command_key_ids.grad.abs().max().item() > 0.0


@pytest.mark.parametrize("device", _available_devices())
def test_psf_mse_shape_loss_and_flux_head_isolation(device: str) -> None:
    b, q, s = 2, 4, 128
    coords_1d = torch.linspace(-63.5, 63.5, s, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords_1d, coords_1d, indexing="ij")
    gaussian_core = (12.0 * torch.exp(-(xx.square() + yy.square()) / (2.0 * 2.2**2))).reshape(1, 1, s * s)
    targ_core = torch.exp(-(xx.square() + yy.square()) / (2.0 * 2.8**2))

    last_pred_psf: torch.Tensor | None = None
    last_target_psf: torch.Tensor | None = None
    last_shape_mse: torch.Tensor | None = None
    last_flux_mse: torch.Tensor | None = None

    # Verify across multiple seeds of realistic peaked (Gaussian core + halo noise) 128x128 logits.
    for seed in (1, 17, 42, 83, 199):
        torch.manual_seed(seed)
        image_logits = (
            gaussian_core + 1.5 * torch.randn(b, q, s * s, device=device, dtype=torch.float32)
        ).detach().requires_grad_(True)
        flux_logit = torch.randn(b, q, 1, device=device, dtype=torch.float32, requires_grad=True)

        p_unit = psf_spatial_softmax(image_logits).unflatten(-1, (s, s))
        pred_psf = p_unit * torch.sigmoid(flux_logit).unsqueeze(-1)

        raw_target = (targ_core + 0.02 * torch.rand(b, q, s, s, device=device, dtype=torch.float32))
        target_psf = raw_target / raw_target.sum((-1, -2), keepdim=True) * 0.82
        target_psf[1, 3].zero_()  # include one zero-flux target stamp to verify valid = true_flux > eps masking

        shape_mse, flux_mse = psf_hellinger_flux_losses(pred_psf, target_psf, shape_loss="mse")
        assert shape_mse.dtype == torch.float32
        assert flux_mse.dtype == torch.float32

        with torch.no_grad():
            true_flux = target_psf.sum((-1, -2), keepdim=True)
            valid = true_flux > 1e-12
            q_unit = torch.where(valid, target_psf / true_flux.clamp_min(1e-12), torch.zeros_like(target_psf))
            expected_dists = (p_unit.detach() - q_unit).square().sum((-1, -2), keepdim=True)
            expected_mse = (expected_dists * valid).sum() / valid.sum()
        torch.testing.assert_close(shape_mse, expected_mse, rtol=1e-6, atol=1e-7)

        shape_mse.backward()
        assert image_logits.grad is not None and image_logits.grad.isfinite().all()
        max_img_grad = image_logits.grad.abs().max().item()
        assert max_img_grad > 0.0
        assert flux_logit.grad is not None and flux_logit.grad.isfinite().all()
        # Because flux enters through external float32 `softmax * sigmoid`, MulBackward0 cancels
        # to O(eps_fp32) (~2e-7 relative to max|dL/d(image_logits)|); verify <= 1e-6 relative bound.
        max_flux_grad = flux_logit.grad.abs().max().item()
        assert max_flux_grad <= 1e-6 * max_img_grad, (seed, max_flux_grad, max_img_grad)

        last_pred_psf = pred_psf.detach()
        last_target_psf = target_psf
        last_shape_mse = shape_mse.detach()
        last_flux_mse = flux_mse.detach()

    # Exact bitwise 0.0 (atol=0) when spatial fractions and flux (sigmoid(0) = 0.5) are exact dyadic rationals.
    dyadic_p = torch.tensor([[[[0.25, 0.25], [0.25, 0.25]]]], device=device, dtype=torch.float32, requires_grad=True)
    dyadic_flux = torch.zeros(1, 1, 1, 1, device=device, dtype=torch.float32, requires_grad=True)
    dyadic_pred = dyadic_p * dyadic_flux.sigmoid()
    dyadic_targ = torch.tensor([[[[0.5, 0.125], [0.125, 0.25]]]], device=device, dtype=torch.float32)
    dyadic_shape, _ = psf_hellinger_flux_losses(dyadic_pred, dyadic_targ, shape_loss="mse")
    dyadic_shape.backward()
    torch.testing.assert_close(dyadic_flux.grad, torch.zeros_like(dyadic_flux.grad), rtol=0.0, atol=0.0)

    # Zero-flux predicted stamps remain well-conditioned with zero gradient (no 1/eps explosion).
    zero_pred = torch.zeros((1, 1, 8, 8), device=device, dtype=torch.float32, requires_grad=True)
    valid_targ = torch.full((1, 1, 8, 8), 0.5 / 64.0, device=device, dtype=torch.float32)
    z_shape, _ = psf_hellinger_flux_losses(zero_pred, valid_targ, shape_loss="mse")
    z_shape.backward()
    assert zero_pred.grad is not None and torch.all(zero_pred.grad == 0)

    # supervised_losses forwards shape_loss="mse" and rejects invalid shape_loss names.
    assert last_pred_psf is not None and last_target_psf is not None
    assert last_shape_mse is not None and last_flux_mse is not None
    pupil = torch.ones(16, 16, device=device)
    phase_pred = torch.zeros(b, 2, 16, 16, device=device)
    _, sup_shape, sup_flux = supervised_losses(
        {"phase_j_rad": phase_pred, "psf": last_pred_psf},
        phase_pred,
        last_target_psf,
        pupil,
        shape_loss="mse",
    )
    torch.testing.assert_close(sup_shape, last_shape_mse, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sup_flux, last_flux_mse, rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="shape_loss"):
        psf_hellinger_flux_losses(last_pred_psf, last_target_psf, shape_loss="l1")  # type: ignore[arg-type]


@pytest.mark.parametrize("device", _available_devices())
def test_encoder_lr_scale_and_ddp_safe_encoder_freeze(device: str) -> None:
    from ultimate_project.training import (
        freeze_encoder_for_step,
        get_lr,
        partition_exposure_encoder_decoder_parameters,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for exposure optimizer tests")

    cfg = _mini_config(dim=24, decoder_dim=16, heads=2, encoder_pairs=1, phase_depth=1, psf_depth=1)
    pupil = torch.ones(32, 32)
    pupil[0, 0] = 0.0

    # 1. Invalid encoder_lr_scale rejected; encoder_lr_scale == 1.0 preserves 1-group Muon + 2-group AdamW.
    torch.manual_seed(91)
    model_one = PSFReconstructionTransformer(pupil, cfg).to(device)
    muon_one, adamw_one = build_exposure_optimizers(model_one, lr=2e-4, weight_decay=0.05, encoder_lr_scale=1.0)
    assert len(muon_one.param_groups) == 1
    assert len(adamw_one.param_groups) == 2
    for bad_scale in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="encoder_lr_scale"):
            build_exposure_optimizers(model_one, encoder_lr_scale=bad_scale)  # type: ignore[arg-type]

    # 2. Verify DDP-safe encoder freeze at BOTH encoder_lr_scale = 1.0 and encoder_lr_scale = 0.25
    #    under weight_decay = 0.05 (on step 0 AND when Muon/AdamW states are already populated),
    #    plus scheduled unfreeze stepping at encoder_lr_scale = 0.25!
    frames = torch.rand(1, 3, 28, 28, device=device)
    commands = torch.randn(1, 3, cfg.modes, device=device)
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [4.0, -3.0, 2200.0]]], device=device)
    target_phase = torch.randn(1, 3, 32, 32, device=device) * model_one.pupil
    target_stamp = torch.full((1, 2, 8, 8), 0.8 / 64.0, device=device)

    for scale_val in (1.0, 0.25):
        torch.manual_seed(97)
        model = PSFReconstructionTransformer(pupil, cfg).to(device).train()
        split = partition_exposure_encoder_decoder_parameters(model)
        muon, adamw = build_exposure_optimizers(model, lr=2e-4, weight_decay=0.05, encoder_lr_scale=scale_val)
        if scale_val == 1.0:
            assert len(muon.param_groups) == 1
            assert len(adamw.param_groups) == 2
        else:
            assert len(muon.param_groups) == 2
            assert len(adamw.param_groups) == 4
            assert muon.param_groups[0]["lr"] == pytest.approx(5e-5, abs=1e-12, rel=0.0)
            assert muon.param_groups[1]["lr"] == pytest.approx(2e-4, abs=1e-12, rel=0.0)
            assert adamw.param_groups[0]["lr"] == pytest.approx(5e-5, abs=1e-12, rel=0.0)
            assert adamw.param_groups[1]["lr"] == pytest.approx(5e-5, abs=1e-12, rel=0.0)
            assert adamw.param_groups[2]["lr"] == pytest.approx(2e-4, abs=1e-12, rel=0.0)
            assert adamw.param_groups[3]["lr"] == pytest.approx(2e-4, abs=1e-12, rel=0.0)

        enc_before = {name: p.detach().clone() for name, p in model.encoder.named_parameters()}
        dec_before = {
            name: p.detach().clone()
            for name, p in (*model.phase_decoder.named_parameters(), *model.psf_decoder.named_parameters())
        }

        # Step 0: full forward/backward/step with frozen encoder; requires_grad stays True and group LRs stay unmutated.
        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)
        out0 = model(frames, commands, queries)
        loss0 = sum(supervised_losses(out0, target_phase, target_stamp, model.pupil))
        loss0.backward()
        assert all(p.requires_grad for p in model.encoder.parameters())

        set_all_lrs(2e-4, muon, adamw)
        freeze_encoder_for_step(model)
        assert all(p.grad is None for p in model.encoder.parameters())
        expected_enc_lr = 2e-4 * scale_val
        assert muon.param_groups[0]["lr"] == pytest.approx(expected_enc_lr, abs=1e-12, rel=0.0)
        assert adamw.param_groups[0]["lr"] == pytest.approx(expected_enc_lr, abs=1e-12, rel=0.0)
        assert get_lr(muon) == pytest.approx(2e-4, abs=1e-12, rel=0.0)
        assert get_lr(adamw) == pytest.approx(2e-4, abs=1e-12, rel=0.0)
        clip_psfr_grad_norms(muon, adamw, max_norm=1.0)
        muon.step()
        adamw.step()

        # All encoder weights and momentum states are bitwise untouched (including zero weight decay!).
        for name, p in model.encoder.named_parameters():
            assert p.requires_grad is True
            torch.testing.assert_close(p, enc_before[name], rtol=0.0, atol=0.0)
            assert p not in muon.state
            assert p not in adamw.state
        dec_changed = sum(
            int((p - dec_before[name]).abs().max().item() > 0.0)
            for name, p in (*model.phase_decoder.named_parameters(), *model.psf_decoder.named_parameters())
        )
        assert dec_changed > 0

        # Step 1: unfreeze and step at scheduled base lr = 2e-4.
        if scale_val == 0.25:
            ref_model = PSFReconstructionTransformer(pupil, cfg).to(device).train()
            ref_model.load_state_dict(model.state_dict())
            ref_muon, ref_adamw = build_exposure_optimizers(
                ref_model, lr=5e-5, weight_decay=0.05, encoder_lr_scale=1.0
            )
            step1_pairs = [(model, muon, adamw, 2e-4), (ref_model, ref_muon, ref_adamw, 5e-5)]
        else:
            ref_model = None
            step1_pairs = [(model, muon, adamw, 2e-4)]

        for mdl, m_opt, a_opt, base_rate in step1_pairs:
            m_opt.zero_grad(set_to_none=True)
            a_opt.zero_grad(set_to_none=True)
            out1 = mdl(frames, commands, queries)
            sum(supervised_losses(out1, target_phase, target_stamp, mdl.pupil)).backward()
            set_all_lrs(base_rate, m_opt, a_opt)
            clip_psfr_grad_norms(m_opt, a_opt, max_norm=0.0)
            m_opt.step()
            a_opt.step()

        if ref_model is not None:
            assert muon.param_groups[0]["lr"] == pytest.approx(5e-5, abs=1e-12, rel=0.0)
            assert muon.param_groups[1]["lr"] == pytest.approx(2e-4, abs=1e-12, rel=0.0)
            assert adamw.param_groups[0]["lr"] == pytest.approx(5e-5, abs=1e-12, rel=0.0)
            assert adamw.param_groups[1]["lr"] == pytest.approx(5e-5, abs=1e-12, rel=0.0)
            assert adamw.param_groups[2]["lr"] == pytest.approx(2e-4, abs=1e-12, rel=0.0)
            assert adamw.param_groups[3]["lr"] == pytest.approx(2e-4, abs=1e-12, rel=0.0)
            active_enc_ids = {id(p) for p in split["enc_muon"] + split["enc_decay"]}
            for (name, p_scaled), (_, p_ref) in zip(
                model.encoder.named_parameters(), ref_model.encoder.named_parameters(), strict=True
            ):
                if id(p_scaled) in active_enc_ids:
                    assert (p_scaled - enc_before[name]).abs().max().item() > 0.0, name
                torch.testing.assert_close(p_scaled, p_ref, rtol=1e-6, atol=1e-7)

        # Step 2: verify populated encoder Muon/AdamW momentum buffers & weights stay bitwise unchanged when frozen!
        enc_step1 = {name: p.detach().clone() for name, p in model.encoder.named_parameters()}
        dec_step1 = {
            name: p.detach().clone()
            for name, p in (*model.phase_decoder.named_parameters(), *model.psf_decoder.named_parameters())
        }
        muon_buf_step1 = {
            id(p): {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in muon.state[p].items()}
            for p in split["enc_muon"]
        }
        adamw_buf_step1 = {
            id(p): {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in adamw.state[p].items()}
            for p in split["enc_decay"] + split["enc_no_decay"]
        }
        assert all(len(buf) > 0 for buf in muon_buf_step1.values())
        assert all(len(buf) > 0 for buf in adamw_buf_step1.values())

        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)
        out2 = model(frames, commands, queries)
        sum(supervised_losses(out2, target_phase, target_stamp, model.pupil)).backward()
        set_all_lrs(2e-4, muon, adamw)
        freeze_encoder_for_step(model, muon, adamw)
        clip_psfr_grad_norms(muon, adamw, max_norm=1.0)
        muon.step()
        adamw.step()
        for name, p in model.encoder.named_parameters():
            torch.testing.assert_close(p, enc_step1[name], rtol=0.0, atol=0.0)
        for p in split["enc_muon"]:
            for k, v in muon_buf_step1[id(p)].items():
                if torch.is_tensor(v):
                    torch.testing.assert_close(muon.state[p][k], v, rtol=0.0, atol=0.0)
                else:
                    assert muon.state[p][k] == v
        for p in split["enc_decay"] + split["enc_no_decay"]:
            for k, v in adamw_buf_step1[id(p)].items():
                if torch.is_tensor(v):
                    torch.testing.assert_close(adamw.state[p][k], v, rtol=0.0, atol=0.0)
                else:
                    assert adamw.state[p][k] == v
        dec_changed_step2 = sum(
            int((p - dec_step1[name]).abs().max().item() > 0.0)
            for name, p in (*model.phase_decoder.named_parameters(), *model.psf_decoder.named_parameters())
        )
        assert dec_changed_step2 > 0


def test_specula_supervised_readers_phase_rms_query_panels_and_baseline(tmp_path: Path) -> None:
    import json
    import numpy as np

    from ultimate_project.data import (
        exposure_phase_and_psf_queries,
        read_supervised_exposures,
        select_stratified_field_indices,
        streaming_mean_psf_baseline,
        training_phase_rms,
    )

    rng = np.random.default_rng(123)
    pupil = np.ones((16, 16), dtype=np.float32)
    pupil[:4, :4] = 0.0
    illuminated = pupil > 0

    # Build full 1,025-field catalog (1 on-axis at -1 + 32x32 grid spanning [-10.5", +10.5"]^2).
    grid_1d = np.linspace(-10.5, 10.5, 32, dtype=np.float32)
    gy, gx = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    field_xy = np.vstack((np.zeros((1, 2), dtype=np.float32), np.stack((gx.ravel(), gy.ravel()), axis=-1)))
    field_ids = np.concatenate((np.array([-1], dtype=np.int64), np.arange(1024, dtype=np.int64)))
    assert field_xy.shape == (1025, 2) and field_ids.shape == (1025,)

    def _write_supervised_exp(
        exp_dir: Path,
        *,
        n_frames: int,
        sample_kind: str = "training",
        run_id: str = "run_0",
        piston_shift: np.ndarray | None = None,
        outside_junk: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        exp_dir.mkdir(parents=True, exist_ok=True)
        np.save(exp_dir / "pupil.npy", pupil)
        np.save(exp_dir / "field_ids.npy", field_ids)
        np.save(exp_dir / "field_xy_arcsec.npy", field_xy)

        base_phase = rng.normal(0.0, 0.6, size=(n_frames, 16, 16)).astype(np.float32) * pupil
        if piston_shift is not None:
            base_phase = base_phase + piston_shift[:, None, None].astype(np.float32) * (pupil > 0)
        if outside_junk != 0.0:
            base_phase[:, ~illuminated] = outside_junk
        np.save(exp_dir / "residual_phase.npy", base_phase)

        # Step-mean J and K stamps in (0, 1] scaled by n_frames as exported by SPECULA.
        j_step = rng.uniform(0.1, 1.0, size=(1025, 8, 8)).astype(np.float32)
        j_step = j_step / j_step.sum(axis=(-1, -2), keepdims=True) * 0.78
        k_step = rng.uniform(0.1, 1.0, size=(1025, 8, 8)).astype(np.float32)
        k_step = k_step / k_step.sum(axis=(-1, -2), keepdims=True) * 0.86
        np.save(exp_dir / "psf_j.npy", (j_step * n_frames).astype(np.float32))
        np.save(exp_dir / "psf_k.npy", (k_step * n_frames).astype(np.float32))

        meta = {
            "run_id": run_id,
            "sample_kind": sample_kind,
            "n_frames": n_frames,
            "bands_nm": [1250.0, 2200.0],
            "phase_wavelength_nm": 1250.0,
            "phase_unit": "rad",
        }
        (exp_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return base_phase, j_step, k_step

    exp0_phase, exp0_j, exp0_k = _write_supervised_exp(tmp_path / "exp0", n_frames=4, run_id="sim_a")
    exp1_phase, exp1_j, exp1_k = _write_supervised_exp(tmp_path / "exp1", n_frames=6, run_id="sim_b")
    _write_supervised_exp(tmp_path / "exp_long", n_frames=10, sample_kind="long_psf", run_id="sim_long")

    # 1. read_supervised_exposures omits max_wind_mps requirement and rejects sample_kind == "long_psf".
    sup_csv = tmp_path / "train_sup.csv"
    sup_csv.write_text("exposure_dir\nexp0\nexp1\n", encoding="utf-8")
    loaded_dirs = read_supervised_exposures(sup_csv)
    assert loaded_dirs == [(tmp_path / "exp0").resolve(), (tmp_path / "exp1").resolve()]

    long_csv = tmp_path / "long.csv"
    long_csv.write_text("exposure_dir\nexp0\nexp_long\n", encoding="utf-8")
    with pytest.raises(ValueError, match="long_psf"):
        read_supervised_exposures(long_csv)
    assert len(read_supervised_exposures(long_csv, reject_long_psf=False)) == 2

    # 2. training_phase_rms matches exact float64 piston-removed illuminated RMS and is piston-invariant.
    rms_clean = training_phase_rms(loaded_dirs, pupil)
    p0 = exp0_phase[:, illuminated].astype(np.float64)
    p1 = exp1_phase[:, illuminated].astype(np.float64)
    p0 = p0 - p0.mean(axis=-1, keepdims=True)
    p1 = p1 - p1.mean(axis=-1, keepdims=True)
    expected_rms = math.sqrt((np.sum(p0**2) + np.sum(p1**2)) / (p0.size + p1.size))
    assert rms_clean == pytest.approx(expected_rms, rel=0.0, abs=1e-12)

    # Write shifted copy of exp0/exp1 with arbitrary per-frame piston + outside-pupil junk.
    exp0_piston = tmp_path / "exp0_piston"
    exp1_piston = tmp_path / "exp1_piston"
    for src, dst, pistons in (
        (tmp_path / "exp0", exp0_piston, np.array([3.5, -2.1, 8.4, -0.7], dtype=np.float32)),
        (tmp_path / "exp1", exp1_piston, np.array([-4.0, 1.2, 0.0, 6.3, -1.9, 2.8], dtype=np.float32)),
    ):
        dst.mkdir()
        np.save(dst / "pupil.npy", pupil)
        ph = np.load(src / "residual_phase.npy") + pistons[:, None, None] * (pupil > 0)
        ph[:, ~illuminated] = 999.0
        np.save(dst / "residual_phase.npy", ph.astype(np.float32))
        (dst / "meta.json").write_text((src / "meta.json").read_text(encoding="utf-8"), encoding="utf-8")
    rms_shifted = training_phase_rms([exp0_piston, exp1_piston], pupil)
    assert rms_shifted == pytest.approx(rms_clean, rel=0.0, abs=1e-6)

    # 3. exposure_phase_and_psf_queries: 1 on-axis + 15 distinct off-axis training draws & stratified val panels.
    for dev in _available_devices():
        gen_a = torch.Generator(device=dev).manual_seed(11)
        gen_b = torch.Generator(device=dev).manual_seed(29)
        ph_a, q_a, st_a = exposure_phase_and_psf_queries(
            tmp_path / "exp0", pupil, mode="train", generator=gen_a, device=dev, frames_expected=4
        )
        _, q_b, _ = exposure_phase_and_psf_queries(
            tmp_path / "exp0", pupil, mode="train", generator=gen_b, device=dev, frames_expected=4
        )
        assert ph_a.shape == (1, 4, 16, 16)
        assert q_a.shape == (1, 32, 3)
        assert st_a.shape == (1, 32, 8, 8)
        # First pair is always on-axis (0, 0) at 1250 nm and 2200 nm, normalized by n_frames=4.
        torch.testing.assert_close(
            q_a[0, :2].cpu(),
            torch.tensor([[0.0, 0.0, 1250.0], [0.0, 0.0, 2200.0]]),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(st_a[0, 0].cpu(), torch.from_numpy(exp0_j[0]), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(st_a[0, 1].cpu(), torch.from_numpy(exp0_k[0]), rtol=1e-6, atol=1e-6)
        # All 16 sampled field (x, y) pairs are distinct and redraw across seeds.
        xy_pairs_a = {tuple(row.tolist()) for row in q_a[0, 0::2, :2].cpu()}
        xy_pairs_b = {tuple(row.tolist()) for row in q_b[0, 0::2, :2].cpu()}
        assert len(xy_pairs_a) == 16
        assert xy_pairs_a != xy_pairs_b

    # Deterministic 64-field and 'all'-field validation panels cover inner & outer corners up to 14.85".
    idx_64_first = select_stratified_field_indices(field_ids, field_xy, 64)
    idx_64_second = select_stratified_field_indices(field_ids, field_xy, "64")
    np.testing.assert_array_equal(idx_64_first, idx_64_second)
    assert len(idx_64_first) == 64 and len(np.unique(idx_64_first)) == 64
    assert field_ids[idx_64_first[0]] == -1
    radii_64 = np.hypot(field_xy[idx_64_first[1:], 0], field_xy[idx_64_first[1:], 1])
    assert np.any((radii_64 > 0.0) & (radii_64 <= 7.5))
    assert np.any(radii_64 > 7.5)
    assert np.max(radii_64) == pytest.approx(math.hypot(10.5, 10.5), abs=1e-4)

    _, q_val64, st_val64 = exposure_phase_and_psf_queries(tmp_path / "exp0", pupil, mode="val", num_fields=64)
    _, q_val_all, st_val_all = exposure_phase_and_psf_queries(tmp_path / "exp0", pupil, mode="val", num_fields="all")
    assert q_val64.shape == (1, 128, 3) and st_val64.shape == (1, 128, 8, 8)
    assert q_val_all.shape == (1, 2050, 3) and st_val_all.shape == (1, 2050, 8, 8)

    # Un-normalized (> n_frames) PSF cubes fail fast on load.
    bad_psf_dir = tmp_path / "exp_bad_flux"
    _write_supervised_exp(bad_psf_dir, n_frames=4, run_id="sim_bad")
    np.save(bad_psf_dir / "psf_j.npy", (exp0_j * 40.0).astype(np.float32))  # 10x too bright!
    with pytest.raises(ValueError, match="flux"):
        exposure_phase_and_psf_queries(bad_psf_dir, pupil, mode="val", num_fields=4)

    # 4. streaming_mean_psf_baseline streams [1025, 2, S, S] step-mean stamps in float64 across exposures.
    baseline = streaming_mean_psf_baseline(loaded_dirs, field_chunk=128)
    assert baseline.shape == (1025, 2, 8, 8)
    assert baseline.dtype == np.float64
    expected_j = 0.5 * (exp0_j.astype(np.float64) + exp1_j.astype(np.float64))
    expected_k = 0.5 * (exp0_k.astype(np.float64) + exp1_k.astype(np.float64))
    np.testing.assert_allclose(baseline[:, 0], expected_j, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(baseline[:, 1], expected_k, rtol=1e-6, atol=1e-7)

    # 5. On-axis tolerance matches on_axis_consistency (<= 1e-6 arcsec accepted; > 1e-6 arcsec rejected).
    bad_on_axis_xy = field_xy.copy()
    bad_on_axis_xy[0] = np.array([5e-6, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="1e-6"):
        select_stratified_field_indices(field_ids, bad_on_axis_xy, 4)

    bad_xy_dir = tmp_path / "exp_bad_on_axis"
    _write_supervised_exp(bad_xy_dir, n_frames=4, run_id="sim_bad_xy")
    np.save(bad_xy_dir / "field_xy_arcsec.npy", bad_on_axis_xy)
    with pytest.raises(ValueError, match="1e-6"):
        exposure_phase_and_psf_queries(bad_xy_dir, pupil, mode="train")

    ok_on_axis_xy = field_xy.copy()
    ok_on_axis_xy[0] = np.array([5e-7, -5e-7], dtype=np.float32)
    ok_xy_dir = tmp_path / "exp_jitter_on_axis"
    _write_supervised_exp(ok_xy_dir, n_frames=4, run_id="sim_jitter_xy")
    np.save(ok_xy_dir / "field_xy_arcsec.npy", ok_on_axis_xy)
    _, q_jit, _ = exposure_phase_and_psf_queries(ok_xy_dir, pupil, mode="val", num_fields=4)
    mini_mdl = PSFReconstructionTransformer(
        pupil,
        _mini_config(frame_size=14, patch_grid=2, dim=16, heads=2, encoder_pairs=1, stamp=8, fft_size=32),
    ).eval()
    with torch.no_grad():
        out_jit = mini_mdl(torch.rand(1, 4, 14, 14), torch.randn(1, 4, 6), q_jit)
        cons_jit = mini_mdl.on_axis_consistency(out_jit, q_jit)
    assert torch.isfinite(cons_jit)


def test_pre_ablation_pretrain_checkpoint_resume_compatibility(tmp_path: Path) -> None:
    from dataclasses import asdict
    from ultimate_project.cli import parse_args
    from ultimate_project.training import encoder_training_settings

    # Unit check: encoder_training_settings strips decoder-only keys added in Change 2
    # and defaults omitted num_registers to 4 on legacy checkpoints.
    new_cfg_dict = asdict(ExposureConfig())
    old_cfg_dict = {
        k: v
        for k, v in new_cfg_dict.items()
        if k not in ("decoder_dim", "psf_use_commands", "num_registers")
    }
    assert "decoder_dim" not in old_cfg_dict and "psf_use_commands" not in old_cfg_dict
    assert "num_registers" not in old_cfg_dict
    assert encoder_training_settings({"config": old_cfg_dict}) == encoder_training_settings(
        {"config": new_cfg_dict}
    )
    assert "num_registers" not in old_cfg_dict  # input dict must not be mutated
    from ultimate_project.training.psfr_runners import _branch_compatible_settings

    legacy_branch_cfg = {k: v for k, v in new_cfg_dict.items() if k != "num_registers"}
    assert _branch_compatible_settings({"config": legacy_branch_cfg}) == _branch_compatible_settings(
        {"config": new_cfg_dict}
    )
    assert "num_registers" not in legacy_branch_cfg

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for pretrain resume regression test")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    _write_mini_specula_exposure(tmp_path / "exp0", pupil, seed=77, run_id="legacy_resume_0")
    manifest = tmp_path / "train.csv"
    manifest.write_text("exposure_dir,max_wind_mps\nexp0,10.0\n", encoding="utf-8")
    ckpt = tmp_path / "legacy_pretrain.pt"

    base_cli = [
        "psfr",
        "pretrain",
        str(manifest),
        "--checkpoint",
        str(ckpt),
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--device",
        "cpu",
    ]
    run_psfr_pretrain(parse_args(base_cli + ["--epochs", "1"]))

    # Simulate a pre-change checkpoint whose saved["settings"]["config"] lacked decoder_dim, psf_use_commands, and num_registers.
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    saved["settings"]["config"].pop("decoder_dim", None)
    saved["settings"]["config"].pop("psf_use_commands", None)
    saved["settings"]["config"].pop("num_registers", None)
    torch.save(saved, ckpt)

    resumed = run_psfr_pretrain(parse_args(base_cli + ["--epochs", "2", "--resume"]))
    assert resumed["epoch"] == 2


def _write_mini_supervised_specula_exposure(
    exp_dir: Path,
    pupil: torch.Tensor,
    *,
    seed: int,
    run_id: str,
    sample_kind: str = "training",
    t_steps: int = 3,
    n_fields: int = 20,
    with_probe: bool = False,
    probe_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    import json
    import numpy as np

    _write_mini_specula_exposure(
        exp_dir,
        pupil,
        seed=seed,
        run_id=run_id,
        with_probe=False,
        t_steps=t_steps,
    )
    rng = np.random.default_rng(seed + 10_000)
    pupil_np = pupil.numpy().astype(np.float32)

    # Residual phase in 1250 nm rad with per-frame piston to exercise auto-demeaning.
    phase = (
        rng.normal(0.0, 0.35, size=(t_steps, 256, 256)).astype(np.float32) * pupil_np
        + rng.normal(0.0, 0.8, size=(t_steps, 1, 1)).astype(np.float32) * (pupil_np > 0)
    )
    np.save(exp_dir / "residual_phase.npy", phase)

    # Field catalog: index 0 on-axis (field_id == -1 at (0, 0)) + n_fields - 1 off-axis points across [-10.5", +10.5"]^2.
    field_ids = np.concatenate((np.array([-1], dtype=np.int64), np.arange(n_fields - 1, dtype=np.int64)))
    angles = np.linspace(0.0, 2.0 * math.pi, max(n_fields - 1, 1), endpoint=False)
    radii = np.linspace(1.0, 10.5, max(n_fields - 1, 1))
    off_xy = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1).astype(np.float32)
    if n_fields >= 2:
        off_xy[-1] = np.array([10.5, 10.5], dtype=np.float32)
    field_xy = np.vstack((np.zeros((1, 2), dtype=np.float32), off_xy))
    np.save(exp_dir / "field_ids.npy", field_ids)
    np.save(exp_dir / "field_xy_arcsec.npy", field_xy)

    # Summed J and K 128x128 PSF stamps (0 < step-mean sum <= 1).
    j_step = rng.uniform(0.05, 1.0, size=(n_fields, 128, 128)).astype(np.float32)
    j_step = j_step / j_step.sum(axis=(-1, -2), keepdims=True) * 0.76
    k_step = rng.uniform(0.05, 1.0, size=(n_fields, 128, 128)).astype(np.float32)
    k_step = k_step / k_step.sum(axis=(-1, -2), keepdims=True) * 0.84
    np.save(exp_dir / "psf_j.npy", (j_step * t_steps).astype(np.float32))
    np.save(exp_dir / "psf_k.npy", (k_step * t_steps).astype(np.float32))

    meta = {
        "applied_command_delay_steps": 1,
        "run_id": run_id,
        "sample_kind": sample_kind,
        "n_frames": t_steps,
        "bands_nm": [1250.0, 2200.0],
        "phase_wavelength_nm": 1250.0,
        "phase_unit": "rad",
    }
    (exp_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    if with_probe:
        scale_arr = np.asarray(probe_scale, dtype=np.float32)[None, :]
        vals = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]], dtype=np.float32) * scale_arr
        np.savez(
            exp_dir / "probe.npz",
            values=vals,
            frame_positions=np.array([0.5, float(max(t_steps - 1, 1)) - 0.5], dtype=np.float32),
        )


def _ddp_supervised_train_worker(
    rank: int, world_size: int, port: int, args_dict: dict[str, object]
) -> None:
    import os
    from types import SimpleNamespace
    from ultimate_project.training import run_psfr_train

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    try:
        run_psfr_train(SimpleNamespace(**args_dict))
    finally:
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


@pytest.mark.parametrize("device", _available_devices())
def test_psfr_train_transfer_freeze_branching_and_command_modes(
    tmp_path: Path, device: str, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop PSFR training tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0  # 4 illuminated 8x8 subapertures

    # 1. Profile CLI supports --decoder-dim and --no-psf-commands cleanly.
    if device == "cpu":
        assert (
            cli_main(
                [
                    "psfr",
                    "profile",
                    "--cpu-smoke",
                    "--dim",
                    "24",
                    "--decoder-dim",
                    "16",
                    "--heads",
                    "2",
                    "--no-psf-commands",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--steps",
                    "1",
                ]
            )
            == 0
        )
        prof_report = json.loads(capsys.readouterr().out)
        assert prof_report["dim"] == 24
        assert prof_report["decoder_dim"] == 16
        assert prof_report["psf_use_commands"] is False

    # Build pretrain manifest with distinct probe RMS [3.0, 5.0, 7.0], plus supervised train/val manifests
    # (omitting max_wind_mps column!) with different probe RMS [1.0, 1.0, 1.0] and sparse probe availability.
    _write_mini_supervised_specula_exposure(
        tmp_path / "pre_0",
        pupil,
        seed=10,
        run_id="pre_sim_0",
        with_probe=True,
        probe_scale=(3.0, 5.0, 7.0),
    )
    pre_manifest = tmp_path / "pretrain.csv"
    pre_manifest.write_text("exposure_dir,max_wind_mps\npre_0,10.0\n", encoding="utf-8")

    for idx in range(3):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"sup_train_{idx}",
            pupil,
            seed=20 + idx,
            run_id=f"sup_train_sim_{idx}",
            with_probe=(idx == 0),
            probe_scale=(1.0, 1.0, 1.0),
        )
    sup_train_manifest = tmp_path / "sup_train.csv"
    sup_train_manifest.write_text(
        "exposure_dir\nsup_train_0\nsup_train_1\nsup_train_2\n",
        encoding="utf-8",
    )

    _write_mini_supervised_specula_exposure(
        tmp_path / "sup_val_0",
        pupil,
        seed=40,
        run_id="sup_val_sim_0",
        with_probe=True,
        probe_scale=(1.0, 1.0, 1.0),
    )
    sup_val_manifest = tmp_path / "sup_val.csv"
    sup_val_manifest.write_text("exposure_dir\nsup_val_0\n", encoding="utf-8")

    # 2. Fail-fast startup rejection of sample_kind == "long_psf" and shared run_id splits.
    _write_mini_supervised_specula_exposure(
        tmp_path / "sup_long",
        pupil,
        seed=50,
        run_id="sup_long_sim",
        sample_kind="long_psf",
    )
    long_manifest = tmp_path / "sup_long.csv"
    long_manifest.write_text("exposure_dir\nsup_long\n", encoding="utf-8")
    with pytest.raises(ValueError, match="long_psf"):
        run_psfr_train(
            parse_args(
                [
                    "psfr",
                    "train",
                    str(long_manifest),
                    "--checkpoint",
                    str(tmp_path / "reject_long.pt"),
                    "--dim",
                    "24",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--device",
                    device,
                ]
            )
        )

    _write_mini_supervised_specula_exposure(
        tmp_path / "sup_val_leak",
        pupil,
        seed=60,
        run_id="sup_train_sim_1",
    )
    leak_manifest = tmp_path / "sup_val_leak.csv"
    leak_manifest.write_text("exposure_dir\nsup_val_leak\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sup_train_sim_1"):
        run_psfr_train(
            parse_args(
                [
                    "psfr",
                    "train",
                    str(sup_train_manifest),
                    "--val-manifest",
                    str(leak_manifest),
                    "--checkpoint",
                    str(tmp_path / "reject_leak.pt"),
                    "--dim",
                    "24",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--device",
                    device,
                ]
            )
        )

    # 3. Pretrain encoder -> transfer into supervised psfr train (--pretrained-encoder, --encoder-lr-scale 0.25,
    #    --freeze-encoder-epochs 1, --decoder-dim 16) -> .stable.pt consistency branching (--branch-from).
    pre_ckpt = tmp_path / f"pre_{device}.pt"
    run_psfr_pretrain(
        parse_args(
            [
                "psfr",
                "pretrain",
                str(pre_manifest),
                "--checkpoint",
                str(pre_ckpt),
                "--subaperture-pitch-m",
                "0.24757",
                "--telemetry-source",
                "probe",
                "--dim",
                "24",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--max-targets",
                "4",
                "--epochs",
                "1",
                "--device",
                device,
            ]
        )
    )
    pre_loaded = torch.load(pre_ckpt, map_location="cpu", weights_only=True)
    expected_probe_scale = pre_loaded["encoder"]["telemetry_adapters.probe.target_scale"]
    torch.testing.assert_close(expected_probe_scale, torch.tensor([3.0, 5.0, 7.0]))

    # Run 5-epoch WSD transfer (--frame-chunk 2 differs from pretrain default 4!), simulating preemption
    # after epoch 1 to verify frozen-epoch bitwise encoder invariance AND lineage-free --resume!
    from unittest.mock import patch
    from ultimate_project.training.psfr_runners import _atomic_save_checkpoint as real_atomic_save

    class _SimulatedPreemption(RuntimeError):
        pass

    sup_ckpt = tmp_path / f"sup_{device}.pt"
    base_sup_cli = [
        "psfr",
        "train",
        str(sup_train_manifest),
        "--val-manifest",
        str(sup_val_manifest),
        "--checkpoint",
        str(sup_ckpt),
        "--telemetry-source",
        "probe",
        "--dim",
        "24",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--frame-chunk",
        "2",
        "--encoder-lr-scale",
        "0.25",
        "--freeze-encoder-epochs",
        "1",
        "--grad-accum",
        "3",
        "--val-queries",
        "8",
        "--query-chunk",
        "6",
        "--schedule",
        "wsd",
        "--warmup-fraction",
        "0.2",
        "--cooldown-fraction",
        "0.2",
        "--epochs",
        "5",
        "--seed",
        "31",
        "--device",
        device,
    ]

    def _preempt_at_epoch(target_path: Path, stop_epoch: int):
        def _wrapped(state: dict, path: Path) -> None:
            real_atomic_save(state, path)
            if path == target_path and int(state["epoch"]) == stop_epoch:
                raise _SimulatedPreemption()

        return _wrapped

    with pytest.raises(_SimulatedPreemption):
        with patch(
            "ultimate_project.training.psfr_runners._atomic_save_checkpoint",
            side_effect=_preempt_at_epoch(sup_ckpt, 1),
        ):
            run_psfr_train(parse_args(base_sup_cli + ["--pretrained-encoder", str(pre_ckpt)]))

    epoch1_state = torch.load(sup_ckpt, map_location="cpu", weights_only=True)
    assert epoch1_state["epoch"] == 1
    for key, val in pre_loaded["encoder"].items():
        torch.testing.assert_close(epoch1_state["encoder"][key].cpu(), val, rtol=0.0, atol=0.0)

    # Strict --resume rejects schedule/LR/horizon changes (use --branch-from for horizon extension).
    for bad_resume_extra in (
        ["--lr", "5e-4"],
        ["--grad-accum", "1"],
        ["--epochs", "6"],
    ):
        override_cli = list(base_sup_cli)
        flag = bad_resume_extra[0]
        if flag in override_cli:
            f_idx = override_cli.index(flag)
            override_cli[f_idx + 1] = bad_resume_extra[1]
        else:
            override_cli.extend(bad_resume_extra)
        with pytest.raises(ValueError, match="schedule"):
            run_psfr_train(parse_args(override_cli + ["--resume"]))

    # Resume from epoch 1 -> 2 with --frame-chunk OMITTED (verifying saved frame_chunk=2 is inherited, not reset to 4),
    # then resume from epoch 2 -> 5 WITHOUT repeating --pretrained-encoder or --frame-chunk!
    omitted_fc_cli = list(base_sup_cli)
    fc_idx = omitted_fc_cli.index("--frame-chunk")
    del omitted_fc_cli[fc_idx : fc_idx + 2]
    with pytest.raises(_SimulatedPreemption):
        with patch(
            "ultimate_project.training.psfr_runners._atomic_save_checkpoint",
            side_effect=_preempt_at_epoch(sup_ckpt, 2),
        ):
            run_psfr_train(parse_args(omitted_fc_cli + ["--resume"]))
    epoch2_state = torch.load(sup_ckpt, map_location="cpu", weights_only=True)
    assert epoch2_state["epoch"] == 2
    assert epoch2_state["settings"]["config"]["frame_chunk"] == 2

    epoch5_state = run_psfr_train(parse_args(omitted_fc_cli + ["--resume"]))
    assert epoch5_state["settings"]["config"]["frame_chunk"] == 2
    stable_ckpt = companion_checkpoint_path(sup_ckpt, "stable")
    best_ckpt = companion_checkpoint_path(sup_ckpt, "best")
    assert sup_ckpt.exists() and stable_ckpt.exists() and best_ckpt.exists()
    stable_loaded = torch.load(stable_ckpt, map_location="cpu", weights_only=True)
    assert stable_loaded["global_step"] == 4
    assert epoch5_state["global_step"] == 5
    assert epoch5_state["settings"]["pretrained_encoder"] == str(pre_ckpt.resolve())
    torch.testing.assert_close(
        epoch5_state["encoder"]["telemetry_adapters.probe.target_scale"].cpu(),
        expected_probe_scale,
        rtol=0.0,
        atol=0.0,
    )
    assert (
        epoch5_state["encoder"]["spatial.command_proj.weight"].cpu()
        - pre_loaded["encoder"]["spatial.command_proj.weight"]
    ).abs().max().item() > 0.0
    assert len(epoch5_state["optimizers"]["muon"]["param_groups"]) == 2
    assert len(epoch5_state["optimizers"]["adamw"]["param_groups"]) == 4

    if device == "cpu":
        # Verify preempted + lineage-free resumed transfer run matches uninterrupted 5-epoch transfer run bitwise!
        sup_unint_ckpt = tmp_path / "sup_uninterrupted_cpu.pt"
        sup_unint_cli = list(base_sup_cli)
        sup_unint_cli[sup_unint_cli.index("--checkpoint") + 1] = str(sup_unint_ckpt)
        sup_unint_state = run_psfr_train(parse_args(sup_unint_cli + ["--pretrained-encoder", str(pre_ckpt)]))
        for key, tensor in epoch5_state["model"].items():
            torch.testing.assert_close(tensor, sup_unint_state["model"][key], rtol=0.0, atol=0.0)

    # Branch from sup.stable.pt (epoch=4, global_step=4) into a 6-epoch consistency run (--consistency-weight 0.1,
    # --psf-shape-loss mse, --phase-weight 2.5, --frame-chunk 1), preempt at epoch 5, and resume WITHOUT --branch-from!
    branch_ckpt = tmp_path / f"branched_{device}.pt"
    branch_resume_cli = [
        "psfr",
        "train",
        str(sup_train_manifest),
        "--val-manifest",
        str(sup_val_manifest),
        "--checkpoint",
        str(branch_ckpt),
        "--telemetry-source",
        "probe",
        "--dim",
        "24",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--frame-chunk",
        "1",
        "--encoder-lr-scale",
        "0.25",
        "--consistency-weight",
        "0.1",
        "--psf-shape-loss",
        "mse",
        "--phase-weight",
        "2.5",
        "--grad-accum",
        "3",
        "--val-queries",
        "8",
        "--query-chunk",
        "6",
        "--schedule",
        "wsd",
        "--warmup-fraction",
        "0.2",
        "--cooldown-fraction",
        "0.2",
        "--epochs",
        "6",
        "--seed",
        "31",
        "--device",
        device,
    ]

    # --branch-from rejects seed changes and effective_batch / lr changes.
    bad_seed_cli = list(branch_resume_cli)
    bad_seed_cli[bad_seed_cli.index("--checkpoint") + 1] = str(tmp_path / f"bad_seed_{device}.pt")
    bad_seed_cli[bad_seed_cli.index("--seed") + 1] = "99"
    with pytest.raises(ValueError, match="seed"):
        run_psfr_train(parse_args(bad_seed_cli + ["--branch-from", str(stable_ckpt)]))

    bad_accum_cli = list(branch_resume_cli)
    bad_accum_cli[bad_accum_cli.index("--checkpoint") + 1] = str(tmp_path / f"bad_accum_{device}.pt")
    bad_accum_cli[bad_accum_cli.index("--grad-accum") + 1] = "1"
    with pytest.raises(ValueError, match="effective batch"):
        run_psfr_train(parse_args(bad_accum_cli + ["--branch-from", str(stable_ckpt)]))

    with pytest.raises(_SimulatedPreemption):
        with patch(
            "ultimate_project.training.psfr_runners._atomic_save_checkpoint",
            side_effect=_preempt_at_epoch(branch_ckpt, 5),
        ):
            run_psfr_train(parse_args(branch_resume_cli + ["--branch-from", str(stable_ckpt)]))

    # Resume the branched run from epoch 5 -> 6 with NO --branch-from and NO --pretrained-encoder!
    branch_state = run_psfr_train(parse_args(branch_resume_cli + ["--resume"]))
    branch_best = companion_checkpoint_path(branch_ckpt, "best")
    assert branch_ckpt.exists() and branch_best.exists()
    assert branch_state["global_step"] == 6
    assert branch_state["settings"]["branched_from"] == str(stable_ckpt.resolve())
    assert branch_state["settings"]["pretrained_encoder"] == str(pre_ckpt.resolve())
    assert branch_state["phase_rms"] == pytest.approx(stable_loaded["phase_rms"], rel=0.0, abs=1e-9)
    torch.testing.assert_close(
        branch_state["encoder"]["telemetry_adapters.probe.target_scale"].cpu(),
        expected_probe_scale,
        rtol=0.0,
        atol=0.0,
    )

    if device == "cpu":
        # Verify preempted + lineage-free resumed branched run matches uninterrupted 6-epoch branched run bitwise!
        branch_unint_ckpt = tmp_path / "branched_uninterrupted_cpu.pt"
        branch_unint_cli = list(branch_resume_cli)
        branch_unint_cli[branch_unint_cli.index("--checkpoint") + 1] = str(branch_unint_ckpt)
        branch_unint_state = run_psfr_train(parse_args(branch_unint_cli + ["--branch-from", str(stable_ckpt)]))
        for key, tensor in branch_state["model"].items():
            torch.testing.assert_close(tensor, branch_unint_state["model"][key], rtol=0.0, atol=0.0)

    # Verify best_val_loss equals unweighted L_phase + L_hellinger + L_flux (BF16 autocast forward on MPS/CUDA, FP32 loss)!
    from ultimate_project.data import exposure_frames, exposure_phase_and_psf_queries, exposure_readings, batch_tensor

    best_loaded = torch.load(branch_best, map_location="cpu", weights_only=True)
    eval_cfg = ExposureConfig(**best_loaded["settings"]["config"])
    eval_mdl = PSFReconstructionTransformer(
        pupil,
        eval_cfg,
        telemetry_adapters={"probe": TelemetryAdapter(3, eval_cfg.dim)},
    ).to(device).eval()
    eval_mdl.load_state_dict(best_loaded["model"])
    eval_dev = torch.device(device)
    eval_bf16 = eval_dev.type == "mps" or (eval_dev.type == "cuda" and torch.cuda.is_bf16_supported())
    with torch.inference_mode():
        v_frames = exposure_frames(tmp_path / "sup_val_0", pupil.numpy(), 0.002).to(device)
        v_read = exposure_readings(tmp_path / "sup_val_0", ["probe"], 702, 3, cadence_s=0.002, delay_steps=1)
        v_cmds = batch_tensor(v_read.pop("dm")[0], device)
        v_tel = {k: (batch_tensor(v[0], device), batch_tensor(v[1], device)) for k, v in v_read.items()}
        v_phase_gt, v_q, v_stamps_gt = exposure_phase_and_psf_queries(
            tmp_path / "sup_val_0", pupil.numpy(), mode="val", num_fields=8, device=device, frames_expected=3
        )
        with torch.autocast(eval_dev.type, dtype=torch.bfloat16, enabled=eval_bf16):
            v_mem = eval_mdl.encode(v_frames, v_cmds, telemetry=v_tel)
            v_ph_pred = eval_mdl.decode_phase(v_mem).float()
            v_psf_parts = [eval_mdl.psf_decoder(v_mem, qc).float() for qc in v_q.split(6, dim=1)]
        v_psf_pred = torch.cat(v_psf_parts, dim=1).float()
    lp, lh, lf = supervised_losses(
        {"phase_j_rad": v_ph_pred, "psf": v_psf_pred},
        v_phase_gt,
        v_stamps_gt,
        eval_mdl.pupil,
        phase_rms=best_loaded["phase_rms"],
        shape_loss="hellinger",
    )
    expected_v_ref = float(lp.item() + lh.item() + lf.item())
    assert branch_state["best_val_loss"] == pytest.approx(expected_v_ref, rel=1e-6, abs=1e-7)

    # 4. --command-mode zero persists setting and is invariant to raw dm_commands.npy amplitudes,
    #    plus bitwise preemption --resume equivalence on CPU with partial --grad-accum 2 tail window!
    if device == "cpu":
        zero_ckpt_a = tmp_path / "zero_a.pt"
        zero_args_base = [
            "psfr",
            "train",
            str(sup_train_manifest),
            "--command-mode",
            "zero",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--phase-depth",
            "1",
            "--psf-depth",
            "1",
            "--grad-accum",
            "2",
            "--warmup-fraction",
            "0.0",
            "--cooldown-fraction",
            "0.0",
            "--epochs",
            "2",
            "--seed",
            "41",
            "--device",
            "cpu",
        ]
        with pytest.raises(_SimulatedPreemption):
            with patch(
                "ultimate_project.training.psfr_runners._atomic_save_checkpoint",
                side_effect=_preempt_at_epoch(zero_ckpt_a, 1),
            ):
                run_psfr_train(parse_args(zero_args_base + ["--checkpoint", str(zero_ckpt_a)]))
        resumed_zero = run_psfr_train(
            parse_args(zero_args_base + ["--checkpoint", str(zero_ckpt_a), "--resume"])
        )
        assert resumed_zero["settings"]["command_mode"] == "zero"
        assert resumed_zero["global_step"] == 4  # 3 exposures with grad_accum=2 -> 2 updates/epoch * 2 epochs

        zero_ckpt_b = tmp_path / "zero_uninterrupted.pt"
        uninterrupted_zero = run_psfr_train(
            parse_args(zero_args_base + ["--checkpoint", str(zero_ckpt_b)])
        )
        for key, tensor in resumed_zero["model"].items():
            torch.testing.assert_close(tensor, uninterrupted_zero["model"][key], rtol=0.0, atol=0.0)

        # Scaling raw dm_commands.npy by 100x leaves --command-mode zero trained weights bitwise identical,
        # while retaining active command_key_ids slots!
        import shutil
        import numpy as np

        scaled_rows = ["exposure_dir"]
        for idx in range(3):
            dst = tmp_path / f"sup_train_100x_{idx}"
            shutil.copytree(tmp_path / f"sup_train_{idx}", dst)
            dm_orig = np.load(dst / "dm_commands.npy")
            np.save(dst / "dm_commands.npy", (dm_orig * 100.0).astype(np.float32))
            scaled_rows.append(f"sup_train_100x_{idx}")
        scaled_manifest = tmp_path / "sup_train_100x.csv"
        scaled_manifest.write_text("\n".join(scaled_rows) + "\n", encoding="utf-8")
        zero_ckpt_100x = tmp_path / "zero_100x.pt"
        scaled_zero_args = ["psfr", "train", str(scaled_manifest)] + zero_args_base[3:] + [
            "--checkpoint",
            str(zero_ckpt_100x),
        ]
        scaled_zero = run_psfr_train(parse_args(scaled_zero_args))
        assert "psf_decoder.command_key_ids" in scaled_zero["model"]
        for key, tensor in scaled_zero["model"].items():
            torch.testing.assert_close(tensor, uninterrupted_zero["model"][key], rtol=0.0, atol=0.0)


@pytest.mark.ddp
def test_psfr_train_two_rank_gloo_ddp_with_frozen_to_unfrozen_transition(tmp_path: Path) -> None:
    import socket
    import torch.multiprocessing as mp

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop DDP supervised training tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0

    for idx in range(3):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"ddp_sup_train_{idx}",
            pupil,
            seed=700 + idx,
            run_id=f"ddp_sup_train_run_{idx}",
            with_probe=(idx == 0),
        )
    _write_mini_supervised_specula_exposure(
        tmp_path / "ddp_sup_val_0",
        pupil,
        seed=800,
        run_id="ddp_sup_val_run_0",
        with_probe=True,
    )
    train_csv = tmp_path / "ddp_sup_train.csv"
    val_csv = tmp_path / "ddp_sup_val.csv"
    train_csv.write_text(
        "exposure_dir\nddp_sup_train_0\nddp_sup_train_1\nddp_sup_train_2\n",
        encoding="utf-8",
    )
    val_csv.write_text("exposure_dir\nddp_sup_val_0\n", encoding="utf-8")
    ckpt = tmp_path / "ddp_sup_train.pt"

    port = _require_loopback_tcp_port()

    args_dict: dict[str, object] = dict(
        manifest=train_csv,
        val_manifest=val_csv,
        checkpoint=ckpt,
        pretrained_encoder=None,
        branch_from=None,
        resume=False,
        encoder_attention="omega",
        command_mode="real",
        psf_use_commands=False,
        cadence_s=0.002,
        command_delay_steps=1,
        telemetry_source=["probe"],
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=2,
        encoder_lr_scale=0.25,
        freeze_encoder_epochs=1,
        phase_weight=1.0,
        shape_weight=1.0,
        flux_weight=1.0,
        psf_shape_loss="hellinger",
        consistency_weight=0.1,
        val_queries="all",
        query_chunk=16,
        epochs=2,
        lr=2e-4,
        weight_decay=0.05,
        clip_grad=1.0,
        grad_accum=2,
        schedule="wsd",
        warmup_fraction=0.0,
        cooldown_fraction=0.5,
        min_lr_ratio=0.1,
        seed=23,
        device="cpu",
    )
    mp.spawn(_ddp_supervised_train_worker, args=(2, port, args_dict), nprocs=2, join=True)

    assert ckpt.exists()
    assert companion_checkpoint_path(ckpt, "stable").exists()
    assert companion_checkpoint_path(ckpt, "best").exists()
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert saved["epoch"] == 2
    assert len(saved["optimizers"]["muon"]["param_groups"]) == 2
    assert len(saved["optimizers"]["adamw"]["param_groups"]) == 4


def _make_bandlimited_ao_seeing_stamp_128(
    *,
    core_share: float = 0.65,
    crop_flux: float = 0.72,
) -> np.ndarray:
    """Construct a positive 128x128 (0.5 * lam/D) AO+seeing PSF stamp strictly bandlimited to u <= D/lambda."""
    import numpy as np

    stamp = 128
    # Pupil radius 32 px inside a 128x128 FFT gives 64/128 = 0.5 * lambda/D per pixel and OTF(u > D/lambda) == 0 identically!
    yy, xx = np.ogrid[-64:64, -64:64]
    disk_r32 = (np.hypot(xx, yy) <= 32.0).astype(np.float64)

    f0 = np.fft.fftshift(np.fft.fft2(disk_r32))
    p0 = np.abs(f0) ** 2
    p0 /= p0.sum()

    rng = np.random.default_rng(12345)
    ky_p = np.fft.fftfreq(stamp) * stamp
    kr_p = np.hypot(ky_p[None, :], ky_p[:, None])
    psd_sqrt = np.exp(-0.5 * (kr_p / 24.0) ** 2)
    halo_acc = np.zeros((stamp, stamp), dtype=np.float64)
    for _ in range(24):
        noise = rng.normal(size=(stamp, stamp)) + 1j * rng.normal(size=(stamp, stamp))
        ph = np.fft.ifft2(noise * psd_sqrt).real
        ph = ph / max(float(ph[disk_r32 > 0].std()), 1e-8) * 1.8
        field = disk_r32 * np.exp(1j * ph)
        pk = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
        halo_acc += pk / pk.sum()

    # Exact D4 dihedral symmetry around DC index 64 so ground-truth stamp has e1 == 0, e2 == 0 while OTF(u > 1) == 0!
    idx_flip = (-np.arange(stamp)) % stamp
    h1 = halo_acc
    h2 = h1[:, idx_flip]
    h3 = h1[idx_flip, :]
    h4 = h2[idx_flip, :]
    halo_sym = 0.125 * (h1 + h2 + h3 + h4 + h1.T + h2.T + h3.T + h4.T)
    halo_sym /= halo_sym.sum()
    return (core_share * p0 + (1.0 - core_share) * halo_sym) * crop_flux


@pytest.mark.parametrize("device", _available_devices())
def test_psfr_eval_wing_dex_zone_hellinger_ellipticity_and_mtf_physics(
    tmp_path: Path, device: str
) -> None:
    import json
    import numpy as np
    from ultimate_project.evaluation import (
        analytical_pixel_scale_mas,
        build_stamp_grid_geometry,
        compute_stamp_wing_and_mtf_metrics,
        evaluate_phase_window,
        evaluate_psf_stamp_batch,
        resolve_exposure_pixel_scales_mas,
    )
    from ultimate_project.optics.pupil import SUBARU_DIAMETER_M

    # 1. Pixel-scale resolution: analytical 0.5 * lambda / D fallback vs meta.json["pixel_scale_mas"] override.
    j_scale_expected = (0.5 * 1250e-9 / SUBARU_DIAMETER_M) * (180.0 * 3600.0 * 1000.0 / math.pi)
    k_scale_expected = (0.5 * 2200e-9 / SUBARU_DIAMETER_M) * (180.0 * 3600.0 * 1000.0 / math.pi)
    assert analytical_pixel_scale_mas(1250.0) == pytest.approx(j_scale_expected, rel=1e-12)
    assert analytical_pixel_scale_mas(2200.0) == pytest.approx(k_scale_expected, rel=1e-12)

    exp_fallback = tmp_path / "scale_fallback"
    exp_fallback.mkdir()
    assert resolve_exposure_pixel_scales_mas(exp_fallback) == pytest.approx(
        (j_scale_expected, k_scale_expected), rel=1e-12
    )
    exp_override = tmp_path / "scale_override"
    exp_override.mkdir()
    (exp_override / "meta.json").write_text(
        json.dumps({"pixel_scale_mas": {"J": 16.5, "K": 29.0}}), encoding="utf-8"
    )
    assert resolve_exposure_pixel_scales_mas(exp_override) == pytest.approx((16.5, 29.0), rel=1e-12)

    # 2. Construct J (1250 nm) and K (2200 nm) 128x128 (0.5 * lam/D) bandlimited AO+seeing stamps.
    j_true = _make_bandlimited_ao_seeing_stamp_128(core_share=0.55, crop_flux=0.70)
    k_true = _make_bandlimited_ao_seeing_stamp_128(core_share=0.72, crop_flux=0.78)
    geom = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    assert geom.nyquist_radius_lam_d == pytest.approx(16.0)
    assert np.array_equal(geom.mask_core | geom.mask_ao | geom.mask_wings, np.ones((128, 128), dtype=bool))
    assert not (geom.mask_core & geom.mask_ao).any()
    assert not (geom.mask_core & geom.mask_wings).any()
    assert not (geom.mask_ao & geom.mask_wings).any()

    # Also verify non-overlapping zone partition when miniature patch_grid=4 has nyquist_lam_d=2.0 < 2.44!
    mini_geom = build_stamp_grid_geometry(8, pupil_diameter_px=32, fft_size=64, patch_grid=4)
    assert np.array_equal(mini_geom.mask_core | mini_geom.mask_ao | mini_geom.mask_wings, np.ones((8, 8), dtype=bool))
    assert not (mini_geom.mask_core & mini_geom.mask_wings).any()

    # Candidate A: perturb ONLY super-Nyquist seeing wings r > 16 lambda/D (> 32 px) by +25% (0.09691 dex).
    j_cand_a = j_true.copy()
    j_cand_a[geom.mask_wings] *= 1.25
    k_cand_a = k_true.copy()
    k_cand_a[geom.mask_wings] *= 1.25

    res_a = evaluate_psf_stamp_batch(
        torch.tensor(np.stack((j_cand_a, k_cand_a)), device=device, dtype=torch.float32)
        if device == "mps"
        else np.stack((j_cand_a, k_cand_a)),
        torch.tensor(np.stack((j_true, k_true)), device=device, dtype=torch.float32)
        if device == "mps"
        else np.stack((j_true, k_true)),
        pixel_scales_mas=[j_scale_expected, k_scale_expected],
        geometry=geom,
        dl_peaks=1.0,
    )
    tol_dex = 2e-4 if device == "mps" else 1e-4
    for band_idx in (0, 1):
        assert res_a["radial_dex_core"][band_idx] == pytest.approx(0.0, abs=1e-7)
        assert res_a["radial_dex_ao_control"][band_idx] == pytest.approx(0.0, abs=1e-7)
        assert res_a["radial_dex_super_nyquist_wings"][band_idx] == pytest.approx(
            math.log10(1.25), rel=0.0, abs=tol_dex
        )
        # Exact 2D zone-partitioned squared Hellinger additivity: H_core^2 + H_ao^2 + H_wings^2 == H^2.
        assert (
            res_a["hellinger_sq_core"][band_idx]
            + res_a["hellinger_sq_ao_control"][band_idx]
            + res_a["hellinger_sq_super_nyquist_wings"][band_idx]
        ) == pytest.approx(res_a["hellinger_sq"][band_idx], rel=0.0, abs=1e-12)
        assert (
            res_a["hellinger_core"][band_idx] ** 2
            + res_a["hellinger_ao_control"][band_idx] ** 2
            + res_a["hellinger_super_nyquist_wings"][band_idx] ** 2
        ) == pytest.approx(res_a["hellinger"][band_idx] ** 2, rel=0.0, abs=1e-12)

    # Candidate B: exact ground truth -> zero error across all regimes and zero MTF beyond u = D / lambda!
    res_b_j = compute_stamp_wing_and_mtf_metrics(j_true, j_true, pixel_scale_mas=j_scale_expected, dl_peak=1.0)
    assert res_b_j["radial_dex_core"] == pytest.approx(0.0, abs=1e-12)
    assert res_b_j["radial_dex_ao_control"] == pytest.approx(0.0, abs=1e-12)
    assert res_b_j["radial_dex_super_nyquist_wings"] == pytest.approx(0.0, abs=1e-12)
    assert res_b_j["hellinger"] == pytest.approx(0.0, abs=1e-12)
    assert res_b_j["mtf_rel_error"] == pytest.approx(0.0, abs=1e-12)
    assert res_b_j["centroid_error_mas"] == pytest.approx(0.0, abs=1e-12)
    assert res_b_j["mtf_beyond_cutoff_true"] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(res_b_j["mtf_true_radial"][~geom.mtf_passband_mask], 0.0, atol=1e-6)

    # Also verify physical Fraunhofer propagation through integrated_on_axis_psf on device has MTF == 0 for u > D/lam!
    prop_cfg = ExposureConfig(frame_size=224, patch_grid=32, stamp=128, fft_size=128)
    yy_p, xx_p = np.ogrid[-32:32, -32:32]
    circ_pupil = torch.tensor((xx_p * xx_p + yy_p * yy_p <= 32 * 32).astype(np.float32), device=device)
    aberr_phase = (
        torch.sin(torch.linspace(-1.0, 1.0, 64, device=device))[None, None, None, :].expand(1, 2, 64, 64)
        * 0.4
    )
    prop_dtype = torch.float32 if device == "mps" else torch.float64
    psf_prop = integrated_on_axis_psf(
        aberr_phase.to(prop_dtype),
        circ_pupil,
        torch.tensor([1250.0], device=device, dtype=prop_dtype),
        prop_cfg,
    )[0]
    res_prop = compute_stamp_wing_and_mtf_metrics(
        psf_prop,
        psf_prop,
        pixel_scale_mas=j_scale_expected,
        pupil=circ_pupil,
        pupil_diameter_px=64,
        fft_size=128,
        patch_grid=32,
    )
    assert res_prop["mtf_beyond_cutoff_true"] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(
        res_prop["mtf_true_radial"][~res_prop["geometry"].mtf_passband_mask],
        0.0,
        atol=1e-6,
    )

    # 3. Anisotropic +x wing stretching: azimuthally rescaled per radial bin so 1D radial profile matches GT,
    #    yet wing_e1_pred > 0 and 2D hellinger_super_nyquist_wings > 0!
    dx = geom.xs_px[None, :]
    dy = geom.ys_px[:, None]
    r2_px = np.maximum(dx * dx + dy * dy, 1e-12)
    cos_2theta = (dx * dx - dy * dy) / r2_px
    j_stretch = j_true.copy()
    j_stretch[geom.mask_wings] *= 1.0 + 0.45 * cos_2theta[geom.mask_wings]
    # Rescale every radial annulus to match j_true's exact annular mean!
    r_flat = geom.r_lam_d.reshape(-1)
    j_stretch_flat = j_stretch.reshape(-1)
    j_true_flat = j_true.reshape(-1)
    for idx, (lo, hi) in enumerate(geom.radial_edges_lam_d):
        in_bin = (r_flat >= lo) & (r_flat <= hi) if idx == 0 else (r_flat > lo) & (r_flat <= hi)
        s_mean = float(j_stretch_flat[in_bin].mean())
        t_mean = float(j_true_flat[in_bin].mean())
        if s_mean > 0.0:
            j_stretch_flat[in_bin] *= t_mean / s_mean
    j_stretch = j_stretch_flat.reshape(128, 128)

    res_stretch = compute_stamp_wing_and_mtf_metrics(j_stretch, j_true, pixel_scale_mas=j_scale_expected, dl_peak=1.0)
    assert res_stretch["radial_dex_super_nyquist_wings"] == pytest.approx(0.0, abs=1e-7)
    assert res_stretch["wing_e1_true"] == pytest.approx(0.0, abs=1e-14)
    assert res_stretch["wing_e2_true"] == pytest.approx(0.0, abs=1e-14)
    assert res_stretch["wing_e1_pred"] > 0.02
    assert res_stretch["wing_e2_pred"] == pytest.approx(0.0, abs=1e-14)
    assert res_stretch["wing_ellipticity_error"] > 0.02
    assert res_stretch["hellinger_super_nyquist_wings"] > 1e-3

    # +y stretch (transpose) flips wing_e1 sign symmetrically (-e1) while keeping wing_e2 == 0.
    res_stretch_y = compute_stamp_wing_and_mtf_metrics(j_stretch.T, j_true, pixel_scale_mas=j_scale_expected, dl_peak=1.0)
    assert res_stretch_y["wing_e1_pred"] == pytest.approx(-res_stretch["wing_e1_pred"], rel=0.0, abs=1e-14)
    assert res_stretch_y["wing_e2_pred"] == pytest.approx(0.0, abs=1e-14)

    # Exact 0.0 (atol=1e-14) wing_e1 and wing_e2 on a circularly symmetric 128 x 128 core + Kolmogorov halo
    # (no -64 Nyquist border bias or 45-degree corner bias), plus off-center shifted stamps and miniature 8 x 8 stamps!
    from ultimate_project.evaluation.psfr_eval import _quadrupole_moments_batch

    psf_kolm = 0.7 * np.exp(-0.5 * (geom.r_lam_d / 1.0) ** 2) + 0.3 * (
        1.0 + (geom.r_lam_d / 3.0) ** 2
    ) ** (-11.0 / 6.0)
    psf_kolm *= 0.80 / psf_kolm.sum()
    res_kolm = compute_stamp_wing_and_mtf_metrics(psf_kolm, psf_kolm, pixel_scale_mas=j_scale_expected, dl_peak=1.0)
    assert res_kolm["core_e1_true"] == pytest.approx(0.0, abs=1e-14)
    assert res_kolm["core_e2_true"] == pytest.approx(0.0, abs=1e-14)
    assert res_kolm["wing_e1_true"] == pytest.approx(0.0, abs=1e-14)
    assert res_kolm["wing_e2_true"] == pytest.approx(0.0, abs=1e-14)
    assert res_kolm["wing_e1_pred"] == pytest.approx(0.0, abs=1e-14)
    assert res_kolm["wing_e2_pred"] == pytest.approx(0.0, abs=1e-14)

    for shift_x, shift_y in ((4.0, -3.0), (-5.0, 2.0), (12.0, 0.0)):
        r_sh = np.hypot(geom.xs_px[None, :] - shift_x, geom.ys_px[:, None] - shift_y) * geom.scale_lam_d_per_px
        psf_sh = 0.7 * np.exp(-0.5 * (r_sh / 1.0) ** 2) + 0.3 * (1.0 + (r_sh / 3.0) ** 2) ** (-11.0 / 6.0)
        psf_sh *= 0.80 / psf_sh.sum()
        # Full pipeline (compute_stamp_wing_and_mtf_metrics) on UNTRUNCATED border-reaching shifted Kolmogorov halo!
        res_sh = compute_stamp_wing_and_mtf_metrics(psf_sh, psf_sh, pixel_scale_mas=j_scale_expected, dl_peak=1.0)
        assert res_sh["core_e1_true"] == pytest.approx(0.0, abs=1e-14)
        assert res_sh["core_e2_true"] == pytest.approx(0.0, abs=1e-14)
        assert res_sh["wing_e1_true"] == pytest.approx(0.0, abs=1e-14)
        assert res_sh["wing_e2_true"] == pytest.approx(0.0, abs=1e-14)

        qm_sh = _quadrupole_moments_batch(
            (psf_sh / psf_sh.sum())[None],
            np.array([shift_x], dtype=np.float64),
            np.array([shift_y], dtype=np.float64),
            geom,
        )
        assert qm_sh["wing_e1"][0] == pytest.approx(0.0, abs=1e-14)
        assert qm_sh["wing_e2"][0] == pytest.approx(0.0, abs=1e-14)

    # Pure integer centroid offsets d in (1, 2, 3, 5) px share the per-pair border-safe wing radius,
    # keeping wing_r2_rel_error and wing_ellipticity_error at machine zero rather than O(d / 64)!
    for d_px in (1.0, 2.0, 3.0, 5.0):
        r_off = np.hypot(geom.xs_px[None, :] - d_px, geom.ys_px[:, None]) * geom.scale_lam_d_per_px
        psf_off = 0.7 * np.exp(-0.5 * (r_off / 1.0) ** 2) + 0.3 * (1.0 + (r_off / 3.0) ** 2) ** (-11.0 / 6.0)
        psf_off *= 0.80 / psf_off.sum()
        res_off = compute_stamp_wing_and_mtf_metrics(psf_off, psf_kolm, pixel_scale_mas=j_scale_expected, dl_peak=1.0)
        assert res_off["wing_r2_rel_error"] == pytest.approx(0.0, abs=1e-12)
        assert res_off["wing_ellipticity_error"] == pytest.approx(0.0, abs=1e-14)

    mini_stamp = np.exp(-0.5 * (mini_geom.r_lam_d / 1.2) ** 2)
    mini_stamp *= 0.75 / mini_stamp.sum()
    res_mini = evaluate_psf_stamp_batch(
        np.zeros_like(mini_stamp)[None],
        mini_stamp[None],
        pixel_scales_mas=[j_scale_expected],
        geometry=mini_geom,
        dl_peaks=1.0,
    )
    for k, val in res_mini.items():
        if k == "geometry":
            continue
        if k in ("ee50_pred_mas", "ee50_abs_error_mas"):
            assert np.isnan(val).all(), k
        else:
            assert np.isfinite(val).all(), k
    assert res_mini["wing_r2_true"][0] > 0.0

    # 4. Centroid shift accuracy in mas and phase piston invariance vs signed piston drift.
    shifted = np.roll(j_true, shift=2, axis=1)  # +2 px shift along +x (col) on interior-supported core
    # Zero wrapped column to avoid periodic wraparound artifact
    shifted[:, :2] = 0.0
    j_ref_clean = j_true.copy()
    j_ref_clean[:, -2:] = 0.0
    shifted_clean = np.roll(j_ref_clean, shift=2, axis=1)
    res_shift = compute_stamp_wing_and_mtf_metrics(shifted_clean, j_ref_clean, pixel_scale_mas=20.0, dl_peak=1.0)
    assert res_shift["centroid_error_mas"] == pytest.approx(40.0, rel=1e-4)

    pupil_2d = np.zeros((16, 16), dtype=np.float32)
    pupil_2d[2:14, 2:14] = 1.0
    rng_ph = np.random.default_rng(77)
    targ_ph = rng_ph.normal(0.0, 0.4, size=(4, 16, 16)).astype(np.float32) * pupil_2d
    pred_ph = targ_ph - targ_ph[:, pupil_2d > 0].mean(axis=-1)[:, None, None] * pupil_2d
    ph_zero = evaluate_phase_window(pred_ph, targ_ph + 3.2 * pupil_2d, pupil_2d)
    assert ph_zero["phase_rms_rad"] == pytest.approx(0.0, abs=1e-7)
    assert ph_zero["signed_piston_rad"] == pytest.approx(0.0, abs=1e-7)

    ph_piston = evaluate_phase_window(pred_ph + 1.75 * pupil_2d, targ_ph, pupil_2d)
    assert ph_piston["phase_rms_rad"] == pytest.approx(0.0, abs=1e-7)
    assert ph_piston["signed_piston_rad"] == pytest.approx(1.75, abs=1e-6)
    assert ph_piston["abs_piston_rad"] == pytest.approx(1.75, abs=1e-6)


def _write_gt_consistent_specula_exposure(
    exp_dir: Path,
    pupil: torch.Tensor,
    *,
    seed: int,
    run_id: str,
    sample_kind: str = "training",
    t_steps: int = 2,
    n_fields: int = 18,
    field_grid_size: int = 32,
    with_probe: bool = True,
    probe_scale: tuple[float, float, float] = (2.0, 4.0, 6.0),
    include_telemetry: bool = True,
) -> None:
    """Write a SPECULA exposure whose on-axis J & K stamps equal n_frames * integrated_on_axis_psf(residual_phase)."""
    import json
    import numpy as np

    if include_telemetry:
        _write_mini_specula_exposure(
            exp_dir,
            pupil,
            seed=seed,
            run_id=run_id,
            with_probe=False,
            t_steps=t_steps,
        )
    else:
        exp_dir.mkdir(parents=True, exist_ok=True)
        np.save(exp_dir / "pupil.npy", pupil.numpy().astype(np.float32))

    rng = np.random.default_rng(seed + 20_000)
    pupil_np = pupil.numpy().astype(np.float32)
    phase = (
        rng.normal(0.0, 0.3, size=(t_steps, 256, 256)).astype(np.float32) * pupil_np
        + rng.normal(0.0, 0.5, size=(t_steps, 1, 1)).astype(np.float32) * (pupil_np > 0)
    )
    np.save(exp_dir / "residual_phase.npy", phase)

    field_ids = np.concatenate((np.array([-1], dtype=np.int64), np.arange(n_fields - 1, dtype=np.int64)))
    angles = np.linspace(0.0, 2.0 * math.pi, max(n_fields - 1, 1), endpoint=False)
    radii = np.linspace(1.5, 10.5, max(n_fields - 1, 1))
    off_xy = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1).astype(np.float32)
    if n_fields >= 2:
        off_xy[-1] = np.array([10.5, 10.5], dtype=np.float32)  # r = 14.85" > 7.5" outer_field
    field_xy = np.vstack((np.zeros((1, 2), dtype=np.float32), off_xy))
    np.save(exp_dir / "field_ids.npy", field_ids)
    np.save(exp_dir / "field_xy_arcsec.npy", field_xy)

    cfg = ExposureConfig()
    phase_t = torch.from_numpy(phase).unsqueeze(0).to(torch.float64)
    on_j = integrated_on_axis_psf(
        phase_t, pupil, torch.tensor([1250.0], dtype=torch.float64), cfg
    )[0].numpy()
    on_k = integrated_on_axis_psf(
        phase_t, pupil, torch.tensor([2200.0], dtype=torch.float64), cfg
    )[0].numpy()

    j_cube = np.empty((n_fields, 128, 128), dtype=np.float32)
    k_cube = np.empty((n_fields, 128, 128), dtype=np.float32)
    j_cube[0] = (on_j * t_steps).astype(np.float32)
    k_cube[0] = (on_k * t_steps).astype(np.float32)
    for f_idx in range(1, n_fields):
        # Smoothly broaden off-axis stamps by field radius to emulate anisoplanatic wings
        r_arc = float(np.hypot(field_xy[f_idx, 0], field_xy[f_idx, 1]))
        halo = rng.uniform(0.02, 0.08, size=(128, 128)).astype(np.float64)
        halo /= halo.sum()
        w = min(0.35, 0.02 * r_arc)
        j_cube[f_idx] = (((1.0 - w) * on_j + w * halo * 0.75) * t_steps).astype(np.float32)
        k_cube[f_idx] = (((1.0 - w) * on_k + w * halo * 0.82) * t_steps).astype(np.float32)

    np.save(exp_dir / "psf_j.npy", j_cube)
    np.save(exp_dir / "psf_k.npy", k_cube)

    meta = {
        "applied_command_delay_steps": 1,
        "run_id": run_id,
        "sample_kind": sample_kind,
        "n_frames": t_steps,
        "bands_nm": [1250.0, 2200.0],
        "phase_wavelength_nm": 1250.0,
        "phase_unit": "rad",
        "stamp_size": 128,
        "full_psf_size": 512,
        "grid_size": field_grid_size,
    }
    (exp_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    if include_telemetry and with_probe:
        scale_arr = np.asarray(probe_scale, dtype=np.float32)[None, :]
        vals = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]], dtype=np.float32) * scale_arr
        np.savez(
            exp_dir / "probe.npz",
            values=vals,
            frame_positions=np.array([0.5, float(max(t_steps - 1, 1)) - 0.5], dtype=np.float32),
        )


def _ddp_psfr_eval_worker(
    rank: int, world_size: int, port: int, args_dict: dict[str, object]
) -> None:
    import os
    from types import SimpleNamespace
    from ultimate_project.evaluation import run_psfr_eval

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    try:
        run_psfr_eval(SimpleNamespace(**args_dict))
    finally:
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


@pytest.mark.ddp
@pytest.mark.parametrize("device", _available_devices())
def test_psfr_eval_end_to_end_pipeline_gt_propagation_baseline_and_ddp(
    tmp_path: Path, device: str
) -> None:
    import json
    import socket
    import numpy as np
    import torch.multiprocessing as mp
    from ultimate_project.cli import main as cli_main

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for end-to-end PSFR pipeline tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0

    # 1. Standalone --check-gt-propagation without --checkpoint (works even on phase+PSF-only exposures,
    #    sample_kind == "long_psf", and science-field meta.json["grid_size"] != 32 without shifting ao_nyquist!).
    _write_gt_consistent_specula_exposure(
        tmp_path / "gt_only_0",
        pupil,
        seed=901,
        run_id="gt_run_0",
        sample_kind="long_psf",
        field_grid_size=16,
        include_telemetry=False,
    )
    gt_only_csv = tmp_path / "gt_only.csv"
    gt_only_csv.write_text("exposure_dir\ngt_only_0\n", encoding="utf-8")
    gt_out_dir = tmp_path / f"gt_audit_{device}"
    assert (
        cli_main(
            [
                "psfr",
                "eval",
                str(gt_only_csv),
                "--check-gt-propagation",
                "--frame-chunk",
                "1",
                "--output-dir",
                str(gt_out_dir),
                "--device",
                device,
            ]
        )
        == 0
    )
    gt_summary = json.loads((gt_out_dir / "summary.json").read_text(encoding="utf-8"))
    assert gt_summary["checkpoint"] is None
    assert "model" not in gt_summary
    assert gt_summary["optical_geometry"]["patch_grid"] == 32
    assert gt_summary["optical_geometry"]["ao_nyquist_radius_lam_d"] == pytest.approx(16.0)
    assert gt_summary["gt_propagation"]["overall"]["hellinger"] == pytest.approx(0.0, abs=1e-6)
    assert gt_summary["gt_propagation"]["overall"]["flux_abs_error"] == pytest.approx(0.0, abs=1e-6)
    assert (gt_out_dir / "metrics.npz").exists()
    assert not (gt_out_dir / "predictions").exists()

    # 2. Full end-to-end CLI pipeline smoke test:
    #    psfr pretrain -> psfr train --pretrained-encoder -> psfr train --branch-from -> psfr eval
    _write_gt_consistent_specula_exposure(
        tmp_path / "pipe_pre_0",
        pupil,
        seed=910,
        run_id="pipe_pre_run_0",
        probe_scale=(3.0, 5.0, 7.0),
    )
    pre_csv = tmp_path / "pipe_pre.csv"
    pre_csv.write_text("exposure_dir,max_wind_mps\npipe_pre_0,8.0\n", encoding="utf-8")

    for idx in range(2):
        _write_gt_consistent_specula_exposure(
            tmp_path / f"pipe_train_{idx}",
            pupil,
            seed=920 + idx,
            run_id=f"pipe_train_run_{idx}",
            probe_scale=(1.0, 1.0, 1.0),
        )
    train_csv = tmp_path / "pipe_train.csv"
    train_csv.write_text("exposure_dir\npipe_train_0\npipe_train_1\n", encoding="utf-8")

    _write_gt_consistent_specula_exposure(
        tmp_path / "pipe_val_0",
        pupil,
        seed=930,
        run_id="pipe_val_run_0",
    )
    _write_gt_consistent_specula_exposure(
        tmp_path / "pipe_val_1",
        pupil,
        seed=931,
        run_id="pipe_val_run_1",
    )
    _write_gt_consistent_specula_exposure(
        tmp_path / "pipe_val_long",
        pupil,
        seed=932,
        run_id="pipe_val_long_run",
        sample_kind="long_psf",
    )
    val_sup_csv = tmp_path / "pipe_val_sup.csv"
    val_sup_csv.write_text("exposure_dir\npipe_val_0\n", encoding="utf-8")
    eval_csv = tmp_path / "pipe_eval.csv"
    eval_csv.write_text("exposure_dir\npipe_val_0\npipe_val_1\n", encoding="utf-8")
    long_eval_csv = tmp_path / "pipe_eval_long.csv"
    long_eval_csv.write_text("exposure_dir\npipe_val_0\npipe_val_long\n", encoding="utf-8")

    # Programmatic runners also reject frame_chunk < 1 or boolean frame_chunk with ValueError.
    from types import SimpleNamespace
    from ultimate_project.evaluation import run_psfr_eval
    from ultimate_project.training import run_psfr_pretrain, run_psfr_profile, run_psfr_train

    for bad_fc in (0, -2, True):
        with pytest.raises(ValueError, match="frame-chunk"):
            run_psfr_pretrain(
                SimpleNamespace(
                    manifest=pre_csv,
                    checkpoint=tmp_path / "bad_pre.pt",
                    subaperture_pitch_m=0.24757,
                    epochs=1,
                    max_targets=4,
                    command_delay_steps=1,
                    mask_fraction=0.75,
                    source_dropout=0.15,
                    frame_chunk=bad_fc,
                )
            )
        with pytest.raises(ValueError, match="frame-chunk"):
            run_psfr_train(SimpleNamespace(manifest=train_csv, checkpoint=tmp_path / "bad_tr.pt", frame_chunk=bad_fc))
        with pytest.raises(ValueError, match="frame-chunk"):
            run_psfr_profile(SimpleNamespace(steps=1, profile_frames=2, cpu_smoke=True, mps_bf16=False, cluster_profile=False, frame_chunk=bad_fc))
        with pytest.raises(ValueError, match="frame-chunk"):
            run_psfr_eval(SimpleNamespace(manifest=gt_only_csv, checkpoint=None, check_gt_propagation=True, frame_chunk=bad_fc))

    pre_ckpt = tmp_path / f"pipe_pre_{device}.pt"
    assert (
        cli_main(
            [
                "psfr",
                "pretrain",
                str(pre_csv),
                "--checkpoint",
                str(pre_ckpt),
                "--subaperture-pitch-m",
                "0.24757",
                "--telemetry-source",
                "probe",
                "--dim",
                "24",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--frame-chunk",
                "1",
                "--max-targets",
                "8",
                "--grad-accum",
                "1",
                "--epochs",
                "1",
                "--device",
                device,
            ]
        )
        == 0
    )
    pre_ep1 = torch.load(pre_ckpt, map_location="cpu", weights_only=True)
    assert pre_ep1["settings"]["config"]["frame_chunk"] == 1

    # Resume psfr pretrain with a CHANGED --frame-chunk (1 -> 3) into epoch 2!
    assert (
        cli_main(
            [
                "psfr",
                "pretrain",
                str(pre_csv),
                "--checkpoint",
                str(pre_ckpt),
                "--subaperture-pitch-m",
                "0.24757",
                "--telemetry-source",
                "probe",
                "--dim",
                "24",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--frame-chunk",
                "3",
                "--max-targets",
                "8",
                "--grad-accum",
                "1",
                "--epochs",
                "2",
                "--resume",
                "--device",
                device,
            ]
        )
        == 0
    )
    pre_ep2 = torch.load(pre_ckpt, map_location="cpu", weights_only=True)
    assert pre_ep2["epoch"] == 2
    assert pre_ep2["settings"]["config"]["frame_chunk"] == 3

    # Resume psfr pretrain with --frame-chunk OMITTED into epoch 3 -> inherits saved frame_chunk == 3 (not 4)!
    assert (
        cli_main(
            [
                "psfr",
                "pretrain",
                str(pre_csv),
                "--checkpoint",
                str(pre_ckpt),
                "--subaperture-pitch-m",
                "0.24757",
                "--telemetry-source",
                "probe",
                "--dim",
                "24",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--max-targets",
                "8",
                "--grad-accum",
                "1",
                "--epochs",
                "3",
                "--resume",
                "--device",
                device,
            ]
        )
        == 0
    )
    pre_ep3 = torch.load(pre_ckpt, map_location="cpu", weights_only=True)
    assert pre_ep3["epoch"] == 3
    assert pre_ep3["settings"]["config"]["frame_chunk"] == 3

    # Verify supervised psfr train --resume ALSO allows changing --frame-chunk (2 -> 1) without resetting best_val_loss!
    from unittest.mock import patch
    from ultimate_project.training.psfr_runners import _atomic_save_checkpoint as real_sup_save

    class _StopAfterEpoch1(RuntimeError):
        pass

    def _stop_sup_ep1(state: dict, path: Path) -> None:
        real_sup_save(state, path)
        if path == sup_ckpt and int(state["epoch"]) == 1:
            raise _StopAfterEpoch1()

    sup_ckpt = tmp_path / f"pipe_sup_{device}.pt"
    sup_base_cli = [
        "psfr",
        "train",
        str(train_csv),
        "--val-manifest",
        str(val_sup_csv),
        "--checkpoint",
        str(sup_ckpt),
        "--telemetry-source",
        "probe",
        "--dim",
        "24",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--encoder-lr-scale",
        "0.5",
        "--freeze-encoder-epochs",
        "1",
        "--grad-accum",
        "1",
        "--val-queries",
        "6",
        "--query-chunk",
        "5",
        "--schedule",
        "wsd",
        "--warmup-fraction",
        "0.0",
        "--cooldown-fraction",
        "0.5",
        "--epochs",
        "2",
        "--device",
        device,
    ]
    with pytest.raises(_StopAfterEpoch1):
        with patch("ultimate_project.training.psfr_runners._atomic_save_checkpoint", side_effect=_stop_sup_ep1):
            cli_main(sup_base_cli + ["--pretrained-encoder", str(pre_ckpt), "--frame-chunk", "2"])

    sup_ep1 = torch.load(sup_ckpt, map_location="cpu", weights_only=True)
    assert sup_ep1["epoch"] == 1
    assert sup_ep1["settings"]["config"]["frame_chunk"] == 2
    assert math.isfinite(sup_ep1["best_val_loss"])

    assert cli_main(sup_base_cli + ["--resume", "--frame-chunk", "1"]) == 0
    sup_ep2 = torch.load(sup_ckpt, map_location="cpu", weights_only=True)
    assert sup_ep2["epoch"] == 2
    assert sup_ep2["settings"]["config"]["frame_chunk"] == 1
    assert sup_ep2["best_val_loss"] <= sup_ep1["best_val_loss"]
    sup_stable = companion_checkpoint_path(sup_ckpt, "stable")
    assert sup_stable.exists()

    branch_ckpt = tmp_path / f"pipe_branch_{device}.pt"
    assert (
        cli_main(
            [
                "psfr",
                "train",
                str(train_csv),
                "--val-manifest",
                str(val_sup_csv),
                "--checkpoint",
                str(branch_ckpt),
                "--branch-from",
                str(sup_stable),
                "--telemetry-source",
                "probe",
                "--dim",
                "24",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--encoder-lr-scale",
                "0.5",
                "--consistency-weight",
                "0.1",
                "--grad-accum",
                "1",
                "--val-queries",
                "6",
                "--query-chunk",
                "5",
                "--schedule",
                "wsd",
                "--warmup-fraction",
                "0.0",
                "--cooldown-fraction",
                "0.5",
                "--epochs",
                "3",
                "--device",
                device,
            ]
        )
        == 0
    )
    branch_best = companion_checkpoint_path(branch_ckpt, "best")
    assert branch_best.exists()

    # Model evaluation (--checkpoint supplied) rejects sample_kind == "long_psf" before running global attention,
    # whereas standalone --check-gt-propagation (no --checkpoint) accepts long_psf!
    with pytest.raises(ValueError, match="long_psf"):
        cli_main(
            [
                "psfr",
                "eval",
                str(long_eval_csv),
                "--checkpoint",
                str(branch_best),
                "--output-dir",
                str(tmp_path / f"reject_long_eval_{device}"),
                "--device",
                device,
            ]
        )
    long_gt_dir = tmp_path / f"long_gt_only_{device}"
    assert (
        cli_main(
            [
                "psfr",
                "eval",
                str(long_eval_csv),
                "--check-gt-propagation",
                "--train-manifest",
                str(train_csv),
                "--frame-chunk",
                "1",
                "--output-dir",
                str(long_gt_dir),
                "--device",
                device,
            ]
        )
        == 0
    )

    eval_dir = tmp_path / f"pipe_eval_out_{device}"
    assert (
        cli_main(
            [
                "psfr",
                "eval",
                str(eval_csv),
                "--checkpoint",
                str(branch_best),
                "--train-manifest",
                str(train_csv),
                "--check-gt-propagation",
                "--query-chunk",
                "7",
                "--frame-chunk",
                "1",
                "--output-dir",
                str(eval_dir),
                "--device",
                device,
            ]
        )
        == 0
    )
    assert (eval_dir / "summary.json").exists()
    assert (eval_dir / "metrics.npz").exists()
    assert not (eval_dir / "predictions").exists()

    eval_summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert eval_summary["num_exposures"] == 2
    assert eval_summary["save_predictions"] is False
    assert eval_summary["gt_propagation"]["overall"]["hellinger"] == pytest.approx(0.0, abs=1e-6)
    assert eval_summary["gt_propagation"]["overall"]["flux_abs_error"] == pytest.approx(0.0, abs=1e-6)

    for section in ("model", "baseline"):
        psf_rep = eval_summary[section]["psf"]
        assert set(psf_rep["by_band"]) == {"J", "K"}
        assert set(psf_rep["by_zone"]) == {"all", "on_axis", "off_axis", "inner_field", "outer_field"}
        assert psf_rep["by_zone"]["on_axis"]["count"] == 4  # 2 exposures * 1 field * 2 bands
        assert psf_rep["by_zone"]["inner_field"]["count"] > 0
        assert psf_rep["by_zone"]["outer_field"]["count"] > 0
        disp = eval_summary[section]["by_run_id"]["dispersion"]
        assert disp["num_runs"] == 2
        assert set(eval_summary[section]["by_run_id"]["runs"]) == {"pipe_val_run_0", "pipe_val_run_1"}

    assert "phase" in eval_summary["model"]
    assert math.isfinite(eval_summary["model"]["phase"]["phase_rms_rad"])
    assert math.isfinite(eval_summary["model"]["phase"]["signed_piston_rad"])

    npz_data = np.load(eval_dir / "metrics.npz")
    assert npz_data["model_hellinger"].shape == (2, 18, 2)
    assert npz_data["baseline_hellinger"].shape == (2, 18, 2)
    assert npz_data["model_radial_dex_by_band_zone"].shape[:2] == (2, 5)
    assert npz_data["model_mtf_rel_error_curve_by_band_zone"].shape[:2] == (2, 5)

    # 3. Verify 2-rank Gloo DDP sharding + --save-predictions matches single-process evaluation on CPU!
    if device == "cpu":
        ddp_eval_dir = tmp_path / "pipe_eval_ddp"
        port = _require_loopback_tcp_port()

        ddp_args: dict[str, object] = dict(
            manifest=eval_csv,
            checkpoint=branch_best,
            output_dir=ddp_eval_dir,
            train_manifest=train_csv,
            check_gt_propagation=True,
            save_predictions=True,
            query_chunk=7,
            cadence_s=0.002,
            command_delay_steps=1,
            diameter_m=7.92223,
            device="cpu",
        )
        mp.spawn(_ddp_psfr_eval_worker, args=(2, port, ddp_args), nprocs=2, join=True)

        ddp_summary = json.loads((ddp_eval_dir / "summary.json").read_text(encoding="utf-8"))
        assert ddp_summary["save_predictions"] is True
        assert ddp_summary["model"]["psf"]["overall"]["hellinger"] == pytest.approx(
            eval_summary["model"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
        )
        assert ddp_summary["model"]["phase"]["phase_rms_rad"] == pytest.approx(
            eval_summary["model"]["phase"]["phase_rms_rad"], rel=1e-6, abs=1e-7
        )
        assert ddp_summary["baseline"]["psf"]["overall"]["radial_dex_super_nyquist_wings"] == pytest.approx(
            eval_summary["baseline"]["psf"]["overall"]["radial_dex_super_nyquist_wings"], rel=1e-6, abs=1e-7
        )
        pred_files = sorted((ddp_eval_dir / "predictions").glob("*.npz"))
        assert len(pred_files) == 2
        pred0 = np.load(pred_files[0])
        assert pred0["psf_j"].shape == (18, 128, 128)
        assert pred0["psf_k"].shape == (18, 128, 128)
        assert pred0["phase_j_rad"].shape == (2, 256, 256)

        # 4. Verify --command-mode zero checkpoint evaluated via psfr eval ignores raw dm_commands.npy amplitudes!
        import shutil

        zero_eval_ckpt = tmp_path / "pipe_zero_ckpt.pt"
        assert (
            cli_main(
                [
                    "psfr",
                    "train",
                    str(train_csv),
                    "--checkpoint",
                    str(zero_eval_ckpt),
                    "--command-mode",
                    "zero",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--grad-accum",
                    "1",
                    "--epochs",
                    "1",
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )
        shutil.copytree(tmp_path / "pipe_val_0", tmp_path / "pipe_val_0_dm100x")
        dm_val = np.load(tmp_path / "pipe_val_0_dm100x" / "dm_commands.npy")
        np.save(tmp_path / "pipe_val_0_dm100x" / "dm_commands.npy", (dm_val * 100.0).astype(np.float32))
        val_100x_csv = tmp_path / "pipe_val_100x.csv"
        val_100x_csv.write_text("exposure_dir\npipe_val_0_dm100x\n", encoding="utf-8")

        z_out_1 = tmp_path / "zero_eval_1"
        z_out_2 = tmp_path / "zero_eval_2"
        assert (
            cli_main(
                ["psfr", "eval", str(val_sup_csv), "--checkpoint", str(zero_eval_ckpt), "--output-dir", str(z_out_1), "--device", "cpu"]
            )
            == 0
        )
        assert (
            cli_main(
                ["psfr", "eval", str(val_100x_csv), "--checkpoint", str(zero_eval_ckpt), "--output-dir", str(z_out_2), "--device", "cpu"]
            )
            == 0
        )
        s1 = json.loads((z_out_1 / "summary.json").read_text(encoding="utf-8"))
        s2 = json.loads((z_out_2 / "summary.json").read_text(encoding="utf-8"))
        assert s1["model"]["command_mode"] == "zero"
        assert s1["model"]["psf"]["overall"]["hellinger"] == pytest.approx(
            s2["model"]["psf"]["overall"]["hellinger"], rel=0.0, abs=0.0
        )
        assert s1["model"]["phase"]["phase_rms_rad"] == pytest.approx(
            s2["model"]["phase"]["phase_rms_rad"], rel=0.0, abs=0.0
        )


def test_probe_step_schedule_wsd_regimes_and_layerscale_rms() -> None:
    from ultimate_project.training import (
        build_probe_step_schedule,
        compute_layerscale_rms,
    )

    steps = build_probe_step_schedule(1000, warmup_steps=50, cooldown_start=800)
    assert len(steps) <= 24
    assert list(steps) == sorted(set(steps))
    assert steps[0] == 0
    assert 49 in steps  # warmup end
    assert 799 in steps  # exact post-step state matching .stable.pt
    assert 800 in steps  # first WSD cooldown step
    assert steps[-1] == 999  # final step

    warm_pts = [s for s in steps if s < 50]
    plat_pts = [s for s in steps if 50 <= s < 800]
    cool_pts = [s for s in steps if s >= 800]
    assert len(warm_pts) >= 4
    assert len(plat_pts) <= 6
    assert len(cool_pts) >= 8  # dense across 20% WSD cooldown vs sparse across 75% plateau

    pupil = torch.zeros(32, 32, dtype=torch.float32)
    pupil[8:24, 8:24] = 1.0
    cfg = ExposureConfig(frame_size=28, patch_grid=4, modes=8, dim=16, heads=2, encoder_pairs=1, phase_depth=1, stamp=8, fft_size=64)
    model = PSFReconstructionTransformer(pupil, cfg)
    rms_map = compute_layerscale_rms(model)
    assert set(rms_map) == {"all", "encoder", "phase_decoder", "psf_decoder"}
    for v in rms_map.values():
        assert v == pytest.approx(1e-4, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("device", _available_devices())
def test_history_jsonl_and_wsd_probes_monotonicity_resume_and_branch(tmp_path: Path, device: str) -> None:
    import hashlib
    import json
    import numpy as np
    from unittest.mock import patch
    from ultimate_project.cli import parse_args
    from ultimate_project.training.psfr_runners import (
        MAX_PROBES_DIR_BYTES,
        MAX_PROBE_SNAPSHOT_BYTES,
        _atomic_save_checkpoint as real_save,
        companion_checkpoint_path,
        companion_history_path,
        companion_probes_dir,
        run_psfr_pretrain,
        run_psfr_train,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for PSFR telemetry tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0

    for idx in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"tel_train_{idx}",
            pupil,
            seed=910 + idx,
            run_id=f"tel_train_run_{idx}",
            with_probe=True,
        )
    _write_mini_supervised_specula_exposure(
        tmp_path / "tel_val_0",
        pupil,
        seed=930,
        run_id="tel_val_run_0",
        with_probe=True,
    )
    _write_mini_supervised_specula_exposure(
        tmp_path / "tel_probe_custom",
        pupil,
        seed=940,
        run_id="tel_probe_custom_run",
        with_probe=False,
    )

    train_pre_csv = tmp_path / "tel_pre_train.csv"
    train_pre_csv.write_text(
        "exposure_dir,max_wind_mps\ntel_train_0,15.0\ntel_train_1,15.0\n",
        encoding="utf-8",
    )
    val_pre_csv = tmp_path / "tel_pre_val.csv"
    val_pre_csv.write_text("exposure_dir,max_wind_mps\ntel_val_0,15.0\n", encoding="utf-8")
    train_sup_csv = tmp_path / "tel_sup_train.csv"
    train_sup_csv.write_text("exposure_dir\ntel_train_0\ntel_train_1\n", encoding="utf-8")
    val_sup_csv = tmp_path / "tel_sup_val.csv"
    val_sup_csv.write_text("exposure_dir\ntel_val_0\n", encoding="utf-8")

    # 1. Without --val-manifest or --probe-exposure: writes .history.jsonl, ZERO .probes/!
    no_val_ckpt = tmp_path / f"pre_noval_{device}.pt"
    run_psfr_pretrain(
        parse_args(
            [
                "psfr",
                "pretrain",
                str(train_pre_csv),
                "--checkpoint",
                str(no_val_ckpt),
                "--subaperture-pitch-m",
                "0.24757",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--grad-accum",
                "1",
                "--epochs",
                "1",
                "--device",
                device,
            ]
        )
    )
    assert companion_history_path(no_val_ckpt).is_file()
    assert not companion_probes_dir(no_val_ckpt).exists()

    # 2. Pretrain WITH --probe-exposure (and no --val-manifest): captures sinh-electron spots & 100% DM dropout OPD!
    pre_probe_ckpt = tmp_path / f"pre_probe_{device}.pt"
    run_psfr_pretrain(
        parse_args(
            [
                "psfr",
                "pretrain",
                str(train_pre_csv),
                "--probe-exposure",
                str(tmp_path / "tel_probe_custom"),
                "--checkpoint",
                str(pre_probe_ckpt),
                "--subaperture-pitch-m",
                "0.24757",
                "--telemetry-source",
                "probe",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--grad-accum",
                "1",
                "--epochs",
                "1",
                "--device",
                device,
            ]
        )
    )
    pre_hist_lines = [
        json.loads(line)
        for line in companion_history_path(pre_probe_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["global_step"] for r in pre_hist_lines] == [0, 1]
    assert "layerscale_rms" in pre_hist_lines[0]
    assert pre_hist_lines[-1]["epoch_end"] is True
    assert "train_epoch_losses" in pre_hist_lines[-1]

    pre_snaps = sorted(companion_probes_dir(pre_probe_ckpt).glob("step_*.npz"))
    assert len(pre_snaps) == 2
    with np.load(pre_snaps[-1]) as p_npz:
        assert str(p_npz["probe_kind"]) == "pretrain"
        assert p_npz["spot_frame_true_electrons"].shape == (224, 224)
        assert p_npz["spot_frame_recon_electrons"].shape == (224, 224)
        assert np.isfinite(p_npz["spot_frame_recon_electrons"]).all()
        assert p_npz["dm_true_opd_nm"].shape[1] == 702
        assert p_npz["dm_recon_dropout_opd_nm"].shape == p_npz["dm_true_opd_nm"].shape
        assert math.isfinite(float(p_npz["dm_dropout_mse"]))

    # 3. Supervised --no-probes suppresses .probes/ even when --val-manifest is supplied.
    if device == "cpu":
        noprobes_ckpt = tmp_path / "sup_noprobes.pt"
        run_psfr_train(
            parse_args(
                [
                    "psfr",
                    "train",
                    str(train_sup_csv),
                    "--val-manifest",
                    str(val_sup_csv),
                    "--no-probes",
                    "--checkpoint",
                    str(noprobes_ckpt),
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--grad-accum",
                    "2",
                    "--val-queries",
                    "4",
                    "--epochs",
                    "1",
                    "--device",
                    "cpu",
                ]
            )
        )
        assert companion_history_path(noprobes_ckpt).is_file()
        assert not companion_probes_dir(noprobes_ckpt).exists()

    # 4. Supervised WSD run with simulated crash + stale tail records -> --resume -> --branch-from .stable.pt.
    sup_ckpt = tmp_path / f"sup_wsd_{device}.pt"
    sup_cli = [
        "psfr",
        "train",
        str(train_sup_csv),
        "--val-manifest",
        str(val_sup_csv),
        "--checkpoint",
        str(sup_ckpt),
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--grad-accum",
        "1",
        "--val-queries",
        "4",
        "--schedule",
        "wsd",
        "--warmup-fraction",
        "0.25",
        "--cooldown-fraction",
        "0.25",
        "--epochs",
        "2",
        "--device",
        device,
    ]

    class _PreemptEpoch1(RuntimeError):
        pass

    def _stop_after_ep1(state: dict, path: Path) -> None:
        real_save(state, path)
        if path == sup_ckpt and int(state["epoch"]) == 1:
            raise _PreemptEpoch1()

    with pytest.raises(_PreemptEpoch1):
        with patch("ultimate_project.training.psfr_runners._atomic_save_checkpoint", side_effect=_stop_after_ep1):
            run_psfr_train(parse_args(sup_cli))

    # Inject simulated crashed post-checkpoint history line (step=2) and stale probe (step_000002.npz).
    sup_hist = companion_history_path(sup_ckpt)
    sup_probes = companion_probes_dir(sup_ckpt)
    with sup_hist.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"global_step": 2, "stale": True}) + "\n")
        fh.write(json.dumps({"global_step": 99, "stale": True}) + "\n")
    np.savez_compressed(sup_probes / "step_000099.npz", stale=np.int64(1))

    run_psfr_train(parse_args(sup_cli + ["--resume"]))
    sup_records = [json.loads(line) for line in sup_hist.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["global_step"] for r in sup_records] == [0, 1, 2, 3]
    assert all("stale" not in r for r in sup_records)
    assert sup_records[1]["epoch_end"] is True and "val_metrics" in sup_records[1]
    assert sup_records[3]["epoch_end"] is True and "val_metrics" in sup_records[3]
    assert not (sup_probes / "step_000099.npz").exists()

    probe_files = sorted(sup_probes.glob("step_*.npz"))
    assert len(probe_files) >= 3
    total_probe_bytes = sum(p.stat().st_size for p in probe_files)
    assert total_probe_bytes < MAX_PROBES_DIR_BYTES
    for pf in probe_files:
        assert pf.stat().st_size <= MAX_PROBE_SNAPSHOT_BYTES

    # Verify post-step probe at cooldown_start - 1 (step 2, since total_updates=4, cooldown_start=3) matches .stable.pt!
    stable_path = companion_checkpoint_path(sup_ckpt, "stable")
    assert stable_path.is_file()
    stable_state = torch.load(stable_path, map_location="cpu", weights_only=True)
    assert stable_state["global_step"] == 3
    assert (sup_probes / "step_000002.npz").is_file()
    with np.load(sup_probes / "step_000002.npz") as snap2:
        assert int(snap2["global_step"]) == 2
        assert snap2["radial_dex_j"].ndim == 1
        assert snap2["mtf_rel_error_j"].ndim == 1
        assert snap2["phase_pred_mid_j_rad"].dtype == np.float16

    parent_hist_sha_before = hashlib.sha256(sup_hist.read_bytes()).hexdigest()
    parent_probe_shas_before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sup_probes.glob("step_*.npz"))
    }

    branch_ckpt = tmp_path / f"sup_branch_{device}.pt"
    branch_cli = [
        "psfr",
        "train",
        str(train_sup_csv),
        "--val-manifest",
        str(val_sup_csv),
        "--checkpoint",
        str(branch_ckpt),
        "--branch-from",
        str(stable_path),
        "--consistency-weight",
        "0.1",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--grad-accum",
        "1",
        "--val-queries",
        "4",
        "--schedule",
        "wsd",
        "--warmup-fraction",
        "0.25",
        "--cooldown-fraction",
        "0.25",
        "--epochs",
        "3",
        "--device",
        device,
    ]
    run_psfr_train(parse_args(branch_cli))

    # Parent history and probes MUST remain 100% bitwise untouched!
    assert hashlib.sha256(sup_hist.read_bytes()).hexdigest() == parent_hist_sha_before
    assert {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sup_probes.glob("step_*.npz"))
    } == parent_probe_shas_before

    # Branched history has unique strictly increasing steps 0..5 (retaining parent 0..2 < start_global_step=3, appending 3..5)!
    branch_hist = companion_history_path(branch_ckpt)
    branch_records = [json.loads(line) for line in branch_hist.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["global_step"] for r in branch_records] == [0, 1, 2, 3, 4, 5]
    assert branch_records[2]["consistency_weight"] == 0.0
    assert branch_records[3]["consistency_weight"] == 0.1
    branch_probe_steps = [
        int(p.stem.split("_")[1]) for p in sorted(companion_probes_dir(branch_ckpt).glob("step_*.npz"))
    ]
    assert branch_probe_steps == sorted(set(branch_probe_steps))
    assert 2 in branch_probe_steps and 5 in branch_probe_steps


def _npy_bytes_versioned(arr: "np.ndarray", *, version: tuple[int, int] = (1, 0), fortran: bool = False) -> bytes:
    import io
    import numpy as np
    import numpy.lib.format as npfmt

    buf = io.BytesIO()
    data = np.asfortranarray(arr) if fortran else np.ascontiguousarray(arr)
    if version == (1, 0):
        npfmt.write_array(buf, data, version=(1, 0), allow_pickle=False)
    else:
        npfmt.write_array(buf, data, version=version, allow_pickle=False)
    return buf.getvalue()


def _write_synthetic_specula_obs_tree(
    obs_dir: Path,
    pupil_f64: "np.ndarray",
    *,
    run_id: str,
    campaign: str,
    profile_ids: list[str],
    observation_index: int,
    zenith_angle_deg: float,
    wind_speed_scale: float,
    wind_speed_m_s: list[float],
    interpolation_alpha: float | None = None,
    num_windows: int = 2,
    t_steps: int = 3,
    modes: int = 6,
    n_fields: int = 8,
    seed: int = 100,
    unpacked_mirror_root: Path | None = None,
    include_long_exposures: bool = True,
    complete: bool = True,
    npy_version: tuple[int, int] = (1, 0),
    shard_schema: str = "dict",
) -> list[Path]:
    import io
    import json
    import tarfile
    import numpy as np

    obs_dir.mkdir(parents=True, exist_ok=True)
    if complete:
        (obs_dir / "DATASET_COMPLETE").write_text("ok\n", encoding="utf-8")

    obs_meta: dict[str, object] = {
        "campaign": campaign,
        "observation_index": observation_index,
        "observation_id": obs_dir.name,
        "profile_ids": profile_ids,
        "interpolation_alpha": interpolation_alpha,
        "zenith_angle_deg": zenith_angle_deg,
        "wind_speed_scale": wind_speed_scale,
        "wind_speed_m_s": wind_speed_m_s,
    }
    (obs_dir / "observation.json").write_text(json.dumps(obs_meta), encoding="utf-8")

    ds_dir = obs_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    step_ns = 2_000_000
    p_side = pupil_f64.shape[0]
    patch_grid = p_side // 8
    frame_side = 7 * patch_grid
    stamp_side = 128

    field_ids = np.concatenate((np.array([-1], dtype=np.int64), np.arange(n_fields - 1, dtype=np.int64)))
    angles = np.linspace(0.0, 2.0 * math.pi, max(n_fields - 1, 1), endpoint=False)
    radii = np.linspace(1.5, 10.5, max(n_fields - 1, 1))
    off_xy = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1).astype(np.float64)
    field_xy = np.vstack((np.zeros((1, 2), dtype=np.float64), off_xy))

    shard_entries: list[object] = []
    unpacked_dirs: list[Path] = []
    cum_psf_j = np.zeros((n_fields, stamp_side, stamp_side), dtype=np.float64)
    cum_psf_k = np.zeros((n_fields, stamp_side, stamp_side), dtype=np.float64)
    cum_frames = 0

    # Pack 1 window per shard when num_windows >= 2 to exercise multi-shard indexing
    for w_idx in range(num_windows):
        shard_name = f"data-{w_idx:06d}.tar"
        tar_path = ds_dir / shard_name
        sample_key = f"{run_id}_{w_idx:06d}"

        frames = rng.uniform(0.5, 25.0, size=(t_steps, frame_side, frame_side)).astype(np.float64)
        dm_cmds = rng.normal(0.0, 0.6, size=(t_steps, modes)).astype(np.float64)
        ctrl_cmds = np.roll(dm_cmds, -1, axis=0)
        ticks = (np.arange(t_steps, dtype=np.int64) + w_idx * t_steps + 5) * step_ns
        dm_ticks = ticks - step_ns

        phase = (
            rng.normal(0.0, 0.35, size=(t_steps, p_side, p_side)).astype(np.float32) * (pupil_f64 > 0)
            + rng.normal(0.0, 0.5, size=(t_steps, 1, 1)).astype(np.float32) * (pupil_f64 > 0)
        ).astype(np.float32)

        j_step = rng.uniform(0.05, 1.0, size=(n_fields, stamp_side, stamp_side)).astype(np.float32)
        j_step = (j_step / j_step.sum(axis=(-1, -2), keepdims=True) * 0.78).astype(np.float32)
        k_step = rng.uniform(0.05, 1.0, size=(n_fields, stamp_side, stamp_side)).astype(np.float32)
        k_step = (k_step / k_step.sum(axis=(-1, -2), keepdims=True) * 0.84).astype(np.float32)
        psf_j_sum = (j_step * t_steps).astype(np.float32)
        psf_k_sum = (k_step * t_steps).astype(np.float32)
        cum_psf_j += psf_j_sum.astype(np.float64)
        cum_psf_k += psf_k_sum.astype(np.float64)
        cum_frames += t_steps

        meta = {
            "run_id": run_id,
            "campaign": campaign,
            "sample_kind": "training",
            "window_index": w_idx,
            "n_frames": t_steps,
            "applied_command_delay_steps": 1,
            "bands_nm": {"J": 1250.0, "K": 2200.0},
            "phase_wavelength_nm": 1250.0,
            "phase_unit": "rad",
        }
        meta_bytes = json.dumps(meta).encode("utf-8")

        probe_buf = io.BytesIO()
        probe_vals = rng.normal(0.0, 1.1, size=(2, 3)).astype(np.float32)
        probe_pos = np.array([0.25, float(t_steps - 1) - 0.25], dtype=np.float32)
        np.savez(probe_buf, values=probe_vals, frame_positions=probe_pos)
        probe_bytes = probe_buf.getvalue()

        arrays_dict = {
            "shwfs_frames.npy": frames,
            "dm_commands.npy": dm_cmds,
            "controller_commands.npy": ctrl_cmds,
            "time_ticks.npy": ticks,
            "dm_command_time_ticks.npy": dm_ticks,
            "pupil.npy": pupil_f64,
            "residual_phase.npy": phase,
            "psf_j.npy": psf_j_sum,
            "psf_k.npy": psf_k_sum,
            "field_ids.npy": field_ids,
            "field_xy_arcsec.npy": field_xy,
        }
        with tarfile.open(tar_path, mode="w:") as tf:
            for fname, arr in arrays_dict.items():
                payload = _npy_bytes_versioned(arr, version=npy_version)
                info = tarfile.TarInfo(name=f"{sample_key}.{fname}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            for bname, bpayload in (("meta.json", meta_bytes), ("probe.npz", probe_bytes)):
                info = tarfile.TarInfo(name=f"{sample_key}.{bname}")
                info.size = len(bpayload)
                tf.addfile(info, io.BytesIO(bpayload))

        if shard_schema == "dict":
            shard_entries.append(
                {
                    "file": shard_name,
                    "samples": 1,
                    "bytes": int(tar_path.stat().st_size),
                }
            )
        else:
            shard_entries.append(shard_name)

        if unpacked_mirror_root is not None:
            u_dir = unpacked_mirror_root / sample_key
            u_dir.mkdir(parents=True, exist_ok=True)
            for fname, arr in arrays_dict.items():
                np.save(u_dir / fname, arr)
            (u_dir / "meta.json").write_bytes(meta_bytes)
            (u_dir / "probe.npz").write_bytes(probe_bytes)
            unpacked_dirs.append(u_dir)

    (ds_dir / "dataset.json").write_text(
        json.dumps({"run_id": run_id, "samples": num_windows, "shards": shard_entries}),
        encoding="utf-8",
    )

    if include_long_exposures:
        long_dir = ds_dir / "long_exposures"
        long_dir.mkdir(parents=True, exist_ok=True)
        long_meta = {
            "run_id": run_id,
            "campaign": campaign,
            "sample_kind": "long_psf",
            "n_frames": cum_frames,
            "bands_nm": {"J": 1250.0, "K": 2200.0},
        }
        long_meta_bytes = json.dumps(long_meta).encode("utf-8")
        long_key = f"{run_id}_long"
        long_tar_path = long_dir / "data-000000.tar"
        with tarfile.open(long_tar_path, mode="w:") as tf:
            for fname, arr in (
                ("field_ids.npy", field_ids),
                ("field_xy_arcsec.npy", field_xy),
                ("psf_j.npy", cum_psf_j.astype(np.float32)),
                ("psf_k.npy", cum_psf_k.astype(np.float32)),
            ):
                payload = _npy_bytes_versioned(arr, version=npy_version)
                info = tarfile.TarInfo(name=f"{long_key}.{fname}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            info = tarfile.TarInfo(name=f"{long_key}.meta.json")
            info.size = len(long_meta_bytes)
            tf.addfile(info, io.BytesIO(long_meta_bytes))
        long_shard_entry: object = (
            {
                "file": "data-000000.tar",
                "samples": 1,
                "bytes": int(long_tar_path.stat().st_size),
            }
            if shard_schema == "dict"
            else "data-000000.tar"
        )
        (long_dir / "dataset.json").write_text(
            json.dumps({"run_id": run_id, "samples": 1, "shards": [long_shard_entry]}),
            encoding="utf-8",
        )
        if unpacked_mirror_root is not None:
            u_long = unpacked_mirror_root / f"{run_id}_long_unpacked"
            u_long.mkdir(parents=True, exist_ok=True)
            np.save(u_long / "field_ids.npy", field_ids)
            np.save(u_long / "field_xy_arcsec.npy", field_xy)
            np.save(u_long / "psf_j.npy", cum_psf_j.astype(np.float32))
            np.save(u_long / "psf_k.npy", cum_psf_k.astype(np.float32))
            (u_long / "meta.json").write_bytes(long_meta_bytes)

    return unpacked_dirs


def test_psfr_index_stratified_splits_and_sufficient_stats_without_tar_rescan(tmp_path: Path) -> None:
    import csv
    import shutil
    import numpy as np
    from ultimate_project.cli import main as cli_main
    from ultimate_project.data.specula import (
        read_exposures,
        read_supervised_exposures,
        training_phase_rms,
        training_scales,
    )

    obs_root = tmp_path / "observations"
    unpacked_root = tmp_path / "unpacked"
    # Non-dyadic float64 pupil values to test float64 -> float32 consistency
    pupil_f64 = np.zeros((32, 32), dtype=np.float64)
    pupil_f64[8:24, 8:24] = 0.85

    unpacked_by_run: dict[str, list[Path]] = {}
    expected_winds: dict[str, float] = {}

    # 10 reference_profile observations in 2 cells of 5 + 10 intermediate_profile in 1 pair of 10 = 20 completed obs
    for c_idx, z_deg in enumerate((0.0, 30.0)):
        for k in range(5):
            obs_num = c_idx * 5 + k
            rid = f"ref_run_{obs_num:03d}"
            winds = [4.2 + obs_num, 11.75 + 0.5 * obs_num, 7.1]
            expected_winds[rid] = max(winds)
            unpacked_by_run[rid] = _write_synthetic_specula_obs_tree(
                obs_root / "reference" / f"obs_{obs_num:06d}",
                pupil_f64,
                run_id=rid,
                campaign="reference_profile",
                profile_ids=["moderate"],
                observation_index=obs_num,
                zenith_angle_deg=z_deg,
                wind_speed_scale=1.0,
                wind_speed_m_s=winds,
                num_windows=2,
                t_steps=3,
                modes=6,
                n_fields=6,
                seed=500 + obs_num,
                unpacked_mirror_root=unpacked_root,
                npy_version=(2, 0) if obs_num % 2 == 1 else (1, 0),
                shard_schema="str" if obs_num == 0 else "dict",
            )

    for k in range(10):
        rid = f"inter_run_{k:03d}"
        winds = [6.0, 18.25 + 0.25 * k]
        expected_winds[rid] = max(winds)
        unpacked_by_run[rid] = _write_synthetic_specula_obs_tree(
            obs_root / "intermediate" / f"obs_{k:06d}",
            pupil_f64,
            run_id=rid,
            campaign="intermediate_profile",
            profile_ids=["good", "moderate"],
            observation_index=k,
            zenith_angle_deg=15.0 + k,
            wind_speed_scale=1.2,
            wind_speed_m_s=winds,
            interpolation_alpha=(k + 0.5) / 10.0,
            num_windows=2,
            t_steps=3,
            modes=6,
            n_fields=6,
            seed=800 + k,
            unpacked_mirror_root=unpacked_root,
        )

    # Incomplete observation lacking DATASET_COMPLETE must be ignored cleanly
    _write_synthetic_specula_obs_tree(
        obs_root / "reference" / "obs_999999",
        pupil_f64,
        run_id="incomplete_run",
        campaign="reference_profile",
        profile_ids=["bad"],
        observation_index=999,
        zenith_angle_deg=60.0,
        wind_speed_scale=2.0,
        wind_speed_m_s=[25.0],
        complete=False,
    )

    idx_dir_a = tmp_path / "index_a"
    idx_dir_b = tmp_path / "index_b"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir_a), "--seed", "20261206", "--num-workers", "1"]) == 0
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir_b), "--seed", "20261206", "--num-workers", "2"]) == 0

    for name in ("train.csv", "val.csv", "test.csv"):
        assert (idx_dir_a / name).read_text(encoding="utf-8") == (idx_dir_b / name).read_text(encoding="utf-8")
    with np.load(idx_dir_a / "obs_stats_and_offsets.npz") as npz_a, np.load(
        idx_dir_b / "obs_stats_and_offsets.npz"
    ) as npz_b:
        assert set(npz_a.files) == set(npz_b.files)
        for key in npz_a.files:
            assert np.array_equal(npz_a[key], npz_b[key]), f"Mismatch in {key} between --num-workers 1 and 2"

    split_runs: dict[str, set[str]] = {}
    split_camps: dict[str, set[str]] = {}
    for split_name, expected_obs_cnt in (("train", 16), ("val", 2), ("test", 2)):
        with (idx_dir_a / f"{split_name}.csv").open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == expected_obs_cnt * 2
        rids = {r["run_id"] for r in rows}
        assert len(rids) == expected_obs_cnt
        split_runs[split_name] = rids
        split_camps[split_name] = {r["campaign"] for r in rows}
        for r in rows:
            assert float(r["max_wind_mps"]) == pytest.approx(expected_winds[r["run_id"]], rel=0.0, abs=1e-7)
            assert "incomplete_run" != r["run_id"]

    # Disjoint run_ids and both campaigns represented in every split (8/1/1 per 10-obs campaign!)
    assert split_runs["train"].isdisjoint(split_runs["val"])
    assert split_runs["train"].isdisjoint(split_runs["test"])
    assert split_runs["val"].isdisjoint(split_runs["test"])
    for split_name in ("train", "val", "test"):
        assert split_camps[split_name] == {"reference_profile", "intermediate_profile"}

    # Compare precomputed sufficient statistics on full train.csv AND arbitrary window subset against unpacked dirs
    train_pre_refs = read_exposures(idx_dir_a / "train.csv")
    train_sup_refs = read_supervised_exposures(idx_dir_a / "train.csv")
    unpacked_train_dirs = [
        unpacked_root / ref.sample_key  # type: ignore[union-attr]
        for ref in train_sup_refs
    ]
    subset_sup_refs = train_sup_refs[:5]  # odd partial-observation window slice!
    subset_unpacked_dirs = unpacked_train_dirs[:5]

    pupil_f32 = pupil_f64.astype(np.float32)
    full_dm_scales_unpacked = training_scales(unpacked_train_dirs, [], modes=6, cadence_s=0.002, delay_steps=1)
    full_phase_rms_unpacked = training_phase_rms(unpacked_train_dirs, pupil_f32)
    sub_dm_scales_unpacked = training_scales(subset_unpacked_dirs, [], modes=6, cadence_s=0.002, delay_steps=1)
    sub_phase_rms_unpacked = training_phase_rms(subset_unpacked_dirs, pupil_f32)

    # Move observations directory away temporarily to PROVE zero .tar payload rescanning!
    moved_obs = tmp_path / "observations_hidden"
    shutil.move(str(obs_root), str(moved_obs))
    try:
        fast_dm_scales = training_scales(train_pre_refs, [], modes=6, cadence_s=0.002, delay_steps=1)
        fast_phase_rms = training_phase_rms(train_sup_refs, pupil_f32)
        fast_sub_dm = training_scales(subset_sup_refs, [], modes=6, cadence_s=0.002, delay_steps=1)
        fast_sub_rms = training_phase_rms(subset_sup_refs, pupil_f32)
    finally:
        shutil.move(str(moved_obs), str(obs_root))

    np.testing.assert_allclose(fast_dm_scales["dm"], full_dm_scales_unpacked["dm"], rtol=1e-6, atol=1e-7)
    assert fast_phase_rms == pytest.approx(full_phase_rms_unpacked, rel=1e-6, abs=1e-7)
    np.testing.assert_allclose(fast_sub_dm["dm"], sub_dm_scales_unpacked["dm"], rtol=1e-6, atol=1e-7)
    assert fast_sub_rms == pytest.approx(sub_phase_rms_unpacked, rel=1e-6, abs=1e-7)

    # Verify CfCA dict shard schema actually populated obs_000001 and rejects mismatched bytes / samples!
    import json as _json

    obs1_ds_path = obs_root / "reference" / "obs_000001" / "dataset" / "dataset.json"
    obs1_ds_orig = _json.loads(obs1_ds_path.read_text(encoding="utf-8"))
    assert isinstance(obs1_ds_orig["shards"][0], dict)
    assert set(obs1_ds_orig["shards"][0]) == {"file", "samples", "bytes"}

    bad_bytes = dict(obs1_ds_orig)
    bad_shard_0 = dict(obs1_ds_orig["shards"][0])
    bad_shard_0["bytes"] = int(bad_shard_0["bytes"]) + 512
    bad_bytes["shards"] = [bad_shard_0, *obs1_ds_orig["shards"][1:]]
    obs1_ds_path.write_text(_json.dumps(bad_bytes), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="byte size"):
            cli_main(["psfr", "index", str(obs_root), "--output-dir", str(tmp_path / "idx_bad_bytes")])
    finally:
        obs1_ds_path.write_text(_json.dumps(obs1_ds_orig), encoding="utf-8")

    bad_samples = dict(obs1_ds_orig)
    bad_shard_s = dict(obs1_ds_orig["shards"][0])
    bad_shard_s["samples"] = 99
    bad_samples["shards"] = [bad_shard_s, *obs1_ds_orig["shards"][1:]]
    obs1_ds_path.write_text(_json.dumps(bad_samples), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="samples"):
            cli_main(["psfr", "index", str(obs_root), "--output-dir", str(tmp_path / "idx_bad_samples")])
    finally:
        obs1_ds_path.write_text(_json.dumps(obs1_ds_orig), encoding="utf-8")


def test_tar_parity_memmap_headers_fd_safety_and_long_psf_guards(tmp_path: Path) -> None:
    import gzip
    import io
    import json
    import pickle
    import tarfile
    import numpy as np
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.data.specula import (
        TarArraySlice,
        _read_tar_npy,
        coerce_exposure_ref,
        exposure_frames,
        exposure_phase_and_psf_queries,
        exposure_pupil,
        exposure_readings,
        read_exposures,
        read_supervised_exposures,
        scan_tar_shard,
        streaming_mean_psf_baseline,
    )
    from ultimate_project.training.psfr_runners import run_psfr_pretrain, run_psfr_train

    obs_root = tmp_path / "obs_root"
    unpacked_root = tmp_path / "unpacked"
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0  # 4 illuminated subapertures on 32x32 grid

    for obs_i in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / f"obs_{obs_i:06d}",
            pupil_f64,
            run_id=f"parity_run_{obs_i}",
            campaign="reference_profile" if obs_i < 2 else "intermediate_profile",
            profile_ids=["good"] if obs_i < 2 else ["good", "moderate"],
            observation_index=obs_i,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[8.0, 14.5],
            interpolation_alpha=(0.4 if obs_i == 2 else None),
            num_windows=2,
            t_steps=3,
            modes=702,
            n_fields=18,
            seed=1200 + obs_i,
            unpacked_mirror_root=unpacked_root,
        )

    idx_dir = tmp_path / "idx"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0

    train_refs = read_supervised_exposures(idx_dir / "train.csv")
    val_refs = read_supervised_exposures(idx_dir / "val.csv")
    pupil_f32 = exposure_pupil(train_refs[0])
    assert len(pickle.dumps(train_refs[0])) > 0

    # 1. Exact bitwise parity (rtol=0, atol=0) between .tar memmap loads and unpacked directories
    for ref in train_refs:
        u_dir = unpacked_root / ref.sample_key  # type: ignore[union-attr]
        torch.testing.assert_close(
            exposure_frames(ref, pupil_f32, 0.002),
            exposure_frames(u_dir, pupil_f32, 0.002),
            rtol=0.0,
            atol=0.0,
        )
        r_tar = exposure_readings(ref, ["probe"], 702, 3, cadence_s=0.002, delay_steps=1)
        r_dir = exposure_readings(u_dir, ["probe"], 702, 3, cadence_s=0.002, delay_steps=1)
        np.testing.assert_array_equal(r_tar["dm"][0], r_dir["dm"][0])
        np.testing.assert_array_equal(r_tar["probe"][0], r_dir["probe"][0])
        np.testing.assert_array_equal(r_tar["probe"][1], r_dir["probe"][1])

        ph_t, q_t, st_t = exposure_phase_and_psf_queries(
            ref,
            pupil_f32,
            mode="train",
            num_fields=16,
            generator=torch.Generator().manual_seed(42),
        )
        ph_d, q_d, st_d = exposure_phase_and_psf_queries(
            u_dir,
            pupil_f32,
            mode="train",
            num_fields=16,
            generator=torch.Generator().manual_seed(42),
        )
        torch.testing.assert_close(ph_t, ph_d, rtol=0.0, atol=0.0)
        torch.testing.assert_close(q_t, q_d, rtol=0.0, atol=0.0)
        torch.testing.assert_close(st_t, st_d, rtol=0.0, atol=0.0)

    unpacked_train = [unpacked_root / r.sample_key for r in train_refs]  # type: ignore[union-attr]
    np.testing.assert_array_equal(
        streaming_mean_psf_baseline(train_refs),
        streaming_mean_psf_baseline(unpacked_train),
    )

    # 2. Unaligned byte offset + FD leak check across 150 repeated transient memmap reads
    unaligned_file = tmp_path / "unaligned_raw.bin"
    arr_orig = np.linspace(-3.5, 9.25, 35, dtype=np.float64).reshape(5, 7)
    unaligned_file.write_bytes(b"XYZ" + arr_orig.tobytes() + b"TAIL")
    sl_unaligned = TarArraySlice(offset=3, size=arr_orig.nbytes, dtype_str="<f8", shape=(5, 7))
    sliced = _read_tar_npy(unaligned_file, sl_unaligned, indices=[1, 3], out_dtype=np.float32)
    np.testing.assert_array_equal(sliced, arr_orig[[1, 3]].astype(np.float32))

    fd_dir = Path("/dev/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else 0
    for _ in range(150):
        _ = exposure_frames(train_refs[0], pupil_f32, 0.002)
        _ = exposure_phase_and_psf_queries(
            train_refs[0],
            pupil_f32,
            mode="train",
            num_fields=4,
            generator=torch.Generator().manual_seed(7),
        )
    if fd_dir.is_dir():
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after - fds_before <= 2

    # 3. Reject fortran_order=True .npy and compressed .tar.gz / gzip-magic .tar
    bad_fortran_tar = tmp_path / "fortran.tar"
    with tarfile.open(bad_fortran_tar, mode="w:") as tf:
        f_bytes = _npy_bytes_versioned(np.ones((4, 4), dtype=np.float32), fortran=True)
        ti = tarfile.TarInfo("s0.pupil.npy")
        ti.size = len(f_bytes)
        tf.addfile(ti, io.BytesIO(f_bytes))
    with pytest.raises(ValueError, match="Fortran-ordered"):
        scan_tar_shard(bad_fortran_tar)

    gz_tar = tmp_path / "compressed.tar.gz"
    gz_tar.write_bytes(gzip.compress(b"hello"))
    with pytest.raises(ValueError, match="Compressed"):
        scan_tar_shard(gz_tar)

    disguised_gz = tmp_path / "disguised.tar"
    disguised_gz.write_bytes(gzip.compress(b"hello"))
    with pytest.raises(ValueError, match="Compressed"):
        scan_tar_shard(disguised_gz)

    # 4. Reject sample_kind == "long_psf" in read_exposures / psfr pretrain
    long_tar_path = obs_root / "obs_000000" / "dataset" / "long_exposures" / "data-000000.tar"
    bad_pre_csv = tmp_path / "bad_pretrain_long.csv"
    bad_pre_csv.write_text(
        f"exposure_dir,max_wind_mps\n{long_tar_path}#parity_run_0_long,12.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="long_psf"):
        read_exposures(bad_pre_csv)

    bad_unpacked_pre_csv = tmp_path / "bad_unpacked_long.csv"
    bad_unpacked_pre_csv.write_text(
        f"exposure_dir,max_wind_mps\n{unpacked_root / 'parity_run_0_long_unpacked'},12.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="long_psf"):
        read_exposures(bad_unpacked_pre_csv)

    # 5. End-to-end psfr pretrain, psfr train, psfr eval, and psfr probes --long-psf-dir on .tar vs unpacked
    if hasattr(torch.optim, "Muon"):
        pre_ckpt = tmp_path / "tar_pre.pt"
        run_psfr_pretrain(
            parse_args(
                [
                    "psfr",
                    "pretrain",
                    str(idx_dir / "train.csv"),
                    "--val-manifest",
                    str(idx_dir / "val.csv"),
                    "--no-probes",
                    "--checkpoint",
                    str(pre_ckpt),
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--max-targets",
                    "4",
                    "--epochs",
                    "1",
                    "--device",
                    "cpu",
                ]
            )
        )
        sup_ckpt = tmp_path / "tar_sup.pt"
        run_psfr_train(
            parse_args(
                [
                    "psfr",
                    "train",
                    str(idx_dir / "train.csv"),
                    "--val-manifest",
                    str(idx_dir / "val.csv"),
                    "--pretrained-encoder",
                    str(pre_ckpt),
                    "--checkpoint",
                    str(sup_ckpt),
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--val-queries",
                    "4",
                    "--epochs",
                    "1",
                    "--device",
                    "cpu",
                ]
            )
        )
        assert cli_main(
            [
                "psfr",
                "eval",
                str(idx_dir / "val.csv"),
                "--checkpoint",
                str(sup_ckpt),
                "--train-manifest",
                str(idx_dir / "train.csv"),
                "--output-dir",
                str(tmp_path / "tar_eval"),
                "--device",
                "cpu",
            ]
        ) == 0

        val_rid = str(coerce_exposure_ref(val_refs[0]).run_id)
        val_obs_idx = int(val_rid.split("_")[-1])
        val_long_dir = obs_root / f"obs_{val_obs_idx:06d}" / "dataset" / "long_exposures"
        val_long_unpacked = unpacked_root / f"{val_rid}_long_unpacked"

        bundle_tar = tmp_path / "bundle_tar"
        bundle_dir = tmp_path / "bundle_dir"
        assert cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(sup_ckpt),
                "--manifest",
                str(idx_dir / "val.csv"),
                "--long-psf-dir",
                str(val_long_dir),
                "--output-dir",
                str(bundle_tar),
                "--device",
                "cpu",
            ]
        ) == 0
        assert cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(sup_ckpt),
                "--manifest",
                str(idx_dir / "val.csv"),
                "--long-psf-dir",
                str(val_long_unpacked),
                "--output-dir",
                str(bundle_dir),
                "--device",
                "cpu",
            ]
        ) == 0
        f01_tar = np.load(bundle_tar / "fig01_exposure.npz")
        f01_dir = np.load(bundle_dir / "fig01_exposure.npz")
        np.testing.assert_array_equal(
            f01_tar["stack_psf_true_on_axis_j"],
            f01_dir["stack_psf_true_on_axis_j"],
        )
        bm_tar = json.loads((bundle_tar / "bundle_manifest.json").read_text(encoding="utf-8"))
        assert bm_tar["stacking_summary"]["long_psf_available"] is True


@pytest.mark.parametrize("device", _available_devices())
def test_num_workers_determinism_val_windows_subsampling_and_campaign_eval(
    tmp_path: Path, device: str
) -> None:
    import json
    import numpy as np
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.data.specula import (
        SpeculaPretrainDataset,
        SpeculaSupervisedDataset,
        build_specula_dataloader,
        exposure_pupil,
        exposure_run_id,
        read_exposures,
        read_supervised_exposures,
        resolve_specula_num_workers,
        subsample_validation_records,
    )
    from ultimate_project.training.psfr_runners import run_psfr_pretrain, run_psfr_train

    assert resolve_specula_num_workers(None, "cuda") == 2
    assert resolve_specula_num_workers(None, "cpu") == 0
    if device == "mps":
        assert resolve_specula_num_workers(None, "mps") == 0

    obs_root = tmp_path / "obs_mw"
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0

    # Create 10 reference_profile + 10 intermediate_profile observations (4 windows each -> 2 val runs = 8 val windows!)
    for k in range(10):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"mw_ref_{k}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[9.5, 15.0],
            num_windows=4,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=2100 + k,
            include_long_exposures=False,
        )
        _write_synthetic_specula_obs_tree(
            obs_root / "intermediate" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"mw_inter_{k}",
            campaign="intermediate_profile",
            profile_ids=["good", "moderate"],
            observation_index=k,
            zenith_angle_deg=20.0,
            wind_speed_scale=1.2,
            wind_speed_m_s=[11.0, 17.5],
            interpolation_alpha=(k + 1) / 11.0,
            num_windows=4,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=2200 + k,
            include_long_exposures=False,
        )

    idx_dir = tmp_path / "idx_mw"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0

    val_sup_all = read_supervised_exposures(idx_dir / "val.csv")
    # 2 validation run_ids (1 reference + 1 intermediate), 4 windows each = 8 windows
    assert len(val_sup_all) == 8

    # 1. subsample_validation_records edge cases: K=1, K=2, K>=M, None, and missing run_id singletons
    sub_k1 = subsample_validation_records(val_sup_all, 1)
    assert len(sub_k1) == 2
    assert [r.window_index for r in sub_k1] == [0, 0]  # type: ignore[union-attr]

    sub_k2 = subsample_validation_records(val_sup_all, 2)
    assert len(sub_k2) == 4
    assert [r.window_index for r in sub_k2] == [0, 3, 0, 3]  # type: ignore[union-attr]
    assert {exposure_run_id(r) for r in sub_k2} == {exposure_run_id(r) for r in val_sup_all}

    sub_k_ge = subsample_validation_records(val_sup_all, 10)
    assert len(sub_k_ge) == 8
    assert subsample_validation_records(val_sup_all, None) == list(val_sup_all)

    no_rid_a = tmp_path / "no_rid_a"
    no_rid_b = tmp_path / "no_rid_b"
    no_rid_a.mkdir()
    no_rid_b.mkdir()
    assert subsample_validation_records([no_rid_a, no_rid_b], 1) == [no_rid_a, no_rid_b]

    # 2. Direct dataset/loader mask & 32-query draw bitwise parity + FD safety with num_workers=2 (macOS spawn!)
    train_pre_sub = read_exposures(idx_dir / "train.csv")[:3]
    train_sup_sub = read_supervised_exposures(idx_dir / "train.csv")[:3]
    pupil_f32 = exposure_pupil(train_sup_sub[0])

    ds_pre_0 = SpeculaPretrainDataset(
        train_pre_sub, pupil_f32, ["probe"], 702, seed=31, epoch=2, max_targets=8
    )
    ds_pre_2 = SpeculaPretrainDataset(
        train_pre_sub, pupil_f32, ["probe"], 702, seed=31, epoch=2, max_targets=8
    )
    items_pre_0 = list(build_specula_dataloader(ds_pre_0, num_workers=0, device="cpu"))
    items_pre_2 = list(build_specula_dataloader(ds_pre_2, num_workers=2, device="cpu"))
    for a, b in zip(items_pre_0, items_pre_2, strict=True):
        assert a["sample_index"] == b["sample_index"]
        assert a["step_seed"] == b["step_seed"]
        torch.testing.assert_close(a["mask"]["visible"], b["mask"]["visible"], rtol=0, atol=0)
        torch.testing.assert_close(a["mask"]["target_patches"], b["mask"]["target_patches"], rtol=0, atol=0)
        torch.testing.assert_close(a["mask"]["visible_rows"]["dm"], b["mask"]["visible_rows"]["dm"], rtol=0, atol=0)

    ds_sup_0 = SpeculaSupervisedDataset(train_sup_sub, pupil_f32, ["probe"], 702, seed=31, epoch=2, num_fields=16)
    ds_sup_2 = SpeculaSupervisedDataset(train_sup_sub, pupil_f32, ["probe"], 702, seed=31, epoch=2, num_fields=16)
    items_sup_0 = list(build_specula_dataloader(ds_sup_0, num_workers=0, device="cpu"))
    items_sup_2 = list(build_specula_dataloader(ds_sup_2, num_workers=2, device="cpu"))
    for a, b in zip(items_sup_0, items_sup_2, strict=True):
        assert a["queries"].shape == (1, 32, 3)
        torch.testing.assert_close(a["field_indices"], b["field_indices"], rtol=0, atol=0)
        torch.testing.assert_close(a["queries"], b["queries"], rtol=0, atol=0)
        torch.testing.assert_close(a["target_stamps"], b["target_stamps"], rtol=0, atol=0)

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for end-to-end worker parity tests")

    # Write compact 3-row train manifest for fast num_workers=0 vs num_workers=2 training parity on `device`
    mini_train_csv = idx_dir / "train_mini.csv"
    train_lines = (idx_dir / "train.csv").read_text(encoding="utf-8").splitlines()
    mini_train_csv.write_text("\n".join(train_lines[:4]) + "\n", encoding="utf-8")

    # 3. Pretrain --num-workers 0 vs --num-workers 2 update parity + --val-windows-per-obs 2 resume persistence
    pre_w0 = tmp_path / f"pre_w0_{device}.pt"
    pre_w2 = tmp_path / f"pre_w2_{device}.pt"
    base_pre = [
        "psfr",
        "pretrain",
        str(mini_train_csv),
        "--val-manifest",
        str(idx_dir / "val.csv"),
        "--no-probes",
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--grad-accum",
        "2",
        "--seed",
        "77",
        "--device",
        device,
    ]
    common_pre = base_pre + ["--val-windows-per-obs", "2", "--epochs", "1"]
    st_pre_0 = run_psfr_pretrain(parse_args(common_pre + ["--checkpoint", str(pre_w0), "--num-workers", "0"]))
    st_pre_2 = run_psfr_pretrain(parse_args(common_pre + ["--checkpoint", str(pre_w2), "--num-workers", "2"]))
    assert st_pre_0["settings"]["val_windows_per_obs"] == 2
    for k_p in st_pre_0["pretrainer"]:
        torch.testing.assert_close(
            st_pre_0["pretrainer"][k_p],
            st_pre_2["pretrainer"][k_p],
            rtol=1e-6,
            atol=1e-6,
        )

    # Omitting --val-windows-per-obs on --resume inherits saved 2; conflicting explicit value raises ValueError!
    if device == "cpu":
        res_st = run_psfr_pretrain(
            parse_args(base_pre + ["--checkpoint", str(pre_w0), "--epochs", "2", "--resume", "--num-workers", "0"])
        )
        assert res_st["settings"]["val_windows_per_obs"] == 2
        with pytest.raises(ValueError, match="configuration"):
            run_psfr_pretrain(
                parse_args(
                    base_pre
                    + ["--checkpoint", str(pre_w0), "--val-windows-per-obs", "3", "--epochs", "3", "--resume"]
                )
            )

    # 4. Supervised --num-workers 0 vs --num-workers 2 update parity + psfr eval by_campaign stratification
    sup_w0 = tmp_path / f"sup_w0_{device}.pt"
    sup_w2 = tmp_path / f"sup_w2_{device}.pt"
    common_sup = [
        "psfr",
        "train",
        str(mini_train_csv),
        "--val-manifest",
        str(idx_dir / "val.csv"),
        "--val-windows-per-obs",
        "2",
        "--no-probes",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--val-queries",
        "4",
        "--grad-accum",
        "2",
        "--epochs",
        "1",
        "--seed",
        "83",
        "--device",
        device,
    ]
    st_sup_0 = run_psfr_train(parse_args(common_sup + ["--checkpoint", str(sup_w0), "--num-workers", "0"]))
    st_sup_2 = run_psfr_train(parse_args(common_sup + ["--checkpoint", str(sup_w2), "--num-workers", "2"]))
    assert st_sup_0["settings"]["val_windows_per_obs"] == 2
    for k_m in st_sup_0["model"]:
        torch.testing.assert_close(
            st_sup_0["model"][k_m],
            st_sup_2["model"][k_m],
            rtol=1e-6,
            atol=1e-6,
        )

    eval_out = tmp_path / f"eval_camp_{device}"
    assert (
        cli_main(
            [
                "psfr",
                "eval",
                str(idx_dir / "val.csv"),
                "--checkpoint",
                str(sup_w0),
                "--train-manifest",
                str(mini_train_csv),
                "--output-dir",
                str(eval_out),
                "--device",
                device,
            ]
        )
        == 0
    )
    summary = json.loads((eval_out / "summary.json").read_text(encoding="utf-8"))
    for section in ("model", "baseline"):
        by_camp = summary[section]["by_campaign"]
        assert set(by_camp) == {"reference_profile", "intermediate_profile"}
        for camp_name in ("reference_profile", "intermediate_profile"):
            assert by_camp[camp_name]["num_exposures"] == 4
            assert by_camp[camp_name]["num_runs"] == 1
            assert set(by_camp[camp_name]["by_band"]) == {"J", "K"}
            assert math.isfinite(by_camp[camp_name]["psf_overall"]["hellinger"])
    assert math.isfinite(summary["model"]["by_campaign"]["reference_profile"]["phase"]["phase_rms_rad"])
    assert math.isfinite(summary["model"]["by_campaign"]["intermediate_profile"]["phase"]["phase_rms_rad"])


def _ddp_sigusr1_worker(rank: int, world_size: int, port: int, args_dict: dict[str, object]) -> None:
    import argparse
    import os
    import signal
    import ultimate_project.training.psfr_runners as psfr_runners

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    orig_clip = psfr_runners.clip_psfr_grad_norms
    calls = 0

    def _wrapped_clip(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if rank == 1 and calls == 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_clip(*c_args, **c_kwargs)

    psfr_runners.clip_psfr_grad_norms = _wrapped_clip  # type: ignore[assignment]
    try:
        psfr_runners.run_psfr_pretrain(argparse.Namespace(**args_dict))
    finally:
        psfr_runners.clip_psfr_grad_norms = orig_clip  # type: ignore[assignment]
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


def _assert_optimizer_state_close(
    opt_a: dict[str, object],
    opt_b: dict[str, object],
    *,
    rtol: float,
    atol: float,
) -> None:
    state_a = opt_a["state"]  # type: ignore[index]
    state_b = opt_b["state"]  # type: ignore[index]
    assert set(state_a.keys()) == set(state_b.keys())  # type: ignore[attr-defined]
    for param_id in state_a:  # type: ignore[attr-defined]
        entry_a = state_a[param_id]  # type: ignore[index]
        entry_b = state_b[param_id]  # type: ignore[index]
        assert set(entry_a.keys()) == set(entry_b.keys())
        for k, val_a in entry_a.items():
            val_b = entry_b[k]
            if isinstance(val_a, torch.Tensor):
                torch.testing.assert_close(val_a, val_b, rtol=rtol, atol=atol)
            else:
                assert val_a == val_b


@pytest.mark.parametrize("device", _available_devices())
def test_mid_epoch_checkpoint_sigusr1_resume_and_max_steps_wsd_parity(
    tmp_path: Path, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os
    import shutil
    import signal
    import ultimate_project.training.psfr_runners as psfr_runners
    from ultimate_project.cli import main as cli_main
    from ultimate_project.training.psfr_telemetry import companion_history_path

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for mid-epoch checkpoint parity tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0

    # 8 exposures with --grad-accum 2 -> 4 updates/epoch; --max-steps 6 spans epoch 0 (steps 0..3) + half of epoch 1 (steps 4..5)!
    exp_root_a = tmp_path / f"sup_a_{device}"
    exp_root_b = tmp_path / f"sup_b_{device}"
    for idx in range(8):
        _write_mini_supervised_specula_exposure(
            exp_root_a / f"exp_{idx}",
            pupil,
            seed=3100 + idx,
            run_id=f"mid_sup_run_{idx}",
            with_probe=(idx % 2 == 0),
        )
    _write_mini_supervised_specula_exposure(
        exp_root_a / "val_0",
        pupil,
        seed=3200,
        run_id="mid_sup_val_0",
        with_probe=True,
    )
    train_rows = ["exposure_dir,max_wind_mps"] + [f"exp_{i},{10.0 + i}" for i in range(8)]
    (exp_root_a / "train.csv").write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    (exp_root_a / "val.csv").write_text("exposure_dir,max_wind_mps\nval_0,11.0\n", encoding="utf-8")
    shutil.copytree(exp_root_a, exp_root_b)

    seed = 41
    order_0 = torch.randperm(8, generator=torch.Generator().manual_seed(seed + 0)).tolist()
    order_1 = torch.randperm(8, generator=torch.Generator().manual_seed(seed + 1)).tolist()
    # Indices completed in epoch 0 before window_cursor=6 and never visited in epoch 0 tail [6:] or epoch 1 prefix [:4]
    completed_only = sorted(set(order_0[:6]) - set(order_0[6:]) - set(order_1[:4]))
    assert len(completed_only) >= 2

    def _sup_cli(manifest_dir: Path, ckpt: Path) -> list[str]:
        return [
            "psfr",
            "train",
            str(manifest_dir / "train.csv"),
            "--val-manifest",
            str(manifest_dir / "val.csv"),
            "--no-probes",
            "--telemetry-source",
            "probe",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--phase-depth",
            "1",
            "--psf-depth",
            "1",
            "--val-queries",
            "4",
            "--grad-accum",
            "2",
            "--save-every-steps",
            "2",
            "--max-steps",
            "6",
            "--warmup-fraction",
            "0.17",
            "--cooldown-fraction",
            "0.34",
            "--seed",
            str(seed),
            "--device",
            device,
            "--checkpoint",
            str(ckpt),
        ]

    # 1. Supervised Run A: uninterrupted 6 updates (--epochs left at default 1, overridden by --max-steps 6)
    ckpt_a = tmp_path / f"ckpt_sup_a_{device}.pt"
    prev_usr1 = signal.getsignal(signal.SIGUSR1)
    prev_term = signal.getsignal(signal.SIGTERM)
    assert cli_main(_sup_cli(exp_root_a, ckpt_a)) == 0
    assert signal.getsignal(signal.SIGUSR1) == prev_usr1
    assert signal.getsignal(signal.SIGTERM) == prev_term

    saved_a = torch.load(ckpt_a, map_location="cpu", weights_only=True)
    stable_a_path = companion_checkpoint_path(ckpt_a, "stable")
    assert stable_a_path.is_file()
    stable_a = torch.load(stable_a_path, map_location="cpu", weights_only=True)
    assert stable_a["global_step"] == 4
    assert saved_a["global_step"] == 6
    assert saved_a["epoch"] == 1
    assert saved_a["window_cursor"] == 4
    assert companion_checkpoint_path(ckpt_a, "best").is_file()

    # 2. Supervised Run B: SIGUSR1 delivered during step 2 (3rd update -> global_step=3, window_cursor=6), then --resume!
    ckpt_b = tmp_path / f"ckpt_sup_b_{device}.pt"
    orig_clip = psfr_runners.clip_psfr_grad_norms
    clip_calls = 0

    def _sigusr1_on_step2(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal clip_calls
        clip_calls += 1
        if clip_calls == 3:
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_clip(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", _sigusr1_on_step2)
    assert cli_main(_sup_cli(exp_root_b, ckpt_b)) == 0
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", orig_clip)
    assert signal.getsignal(signal.SIGUSR1) == prev_usr1
    assert signal.getsignal(signal.SIGTERM) == prev_term

    mid_b = torch.load(ckpt_b, map_location="cpu", weights_only=True)
    assert mid_b["global_step"] == 3
    assert mid_b["epoch"] == 0
    assert mid_b["window_cursor"] == 6
    assert mid_b["saved_stable"] is False
    assert not companion_checkpoint_path(ckpt_b, "stable").exists()

    # Delete residual_phase.npy and dm_commands.npy of completed-only exposure on disk to prove zero rescan on --resume!
    dead_idx = next(i for i in completed_only if i != 0)
    (exp_root_b / f"exp_{dead_idx}" / "residual_phase.npy").unlink()
    (exp_root_b / f"exp_{dead_idx}" / "dm_commands.npy").unlink()
    # Even exp_0's residual_phase.npy is never rescanned on --resume if exp_0 was completed-only!
    for i_done in completed_only:
        rp = exp_root_b / f"exp_{i_done}" / "residual_phase.npy"
        if rp.exists():
            rp.unlink()

    assert cli_main(_sup_cli(exp_root_b, ckpt_b) + ["--resume"]) == 0
    saved_b = torch.load(ckpt_b, map_location="cpu", weights_only=True)
    stable_b = torch.load(companion_checkpoint_path(ckpt_b, "stable"), map_location="cpu", weights_only=True)
    assert stable_b["global_step"] == 4
    assert saved_b["global_step"] == 6
    assert saved_b["epoch"] == 1
    assert saved_b["window_cursor"] == 4

    tol = 0.0 if device == "cpu" else 1e-5
    for k in saved_a["model"]:
        torch.testing.assert_close(saved_a["model"][k], saved_b["model"][k], rtol=tol, atol=tol)
        torch.testing.assert_close(stable_a["model"][k], stable_b["model"][k], rtol=tol, atol=tol)
    _assert_optimizer_state_close(saved_a["optimizers"]["muon"], saved_b["optimizers"]["muon"], rtol=tol, atol=tol)
    _assert_optimizer_state_close(saved_a["optimizers"]["adamw"], saved_b["optimizers"]["adamw"], rtol=tol, atol=tol)

    hist_a = [json.loads(line) for line in companion_history_path(ckpt_a).read_text().splitlines() if line.strip()]
    hist_b = [json.loads(line) for line in companion_history_path(ckpt_b).read_text().splitlines() if line.strip()]
    assert [r["global_step"] for r in hist_a] == [0, 1, 2, 3, 4, 5]
    assert [r["global_step"] for r in hist_b] == [0, 1, 2, 3, 4, 5]
    assert [r["schedule_phase"] for r in hist_b] == ["warmup", "stable", "stable", "stable", "cooldown", "cooldown"]
    assert [r["lr"] for r in hist_a] == pytest.approx([r["lr"] for r in hist_b], rel=0.0, abs=1e-12)
    if device == "cpu":
        assert hist_a[3]["train_epoch_losses"] == pytest.approx(hist_b[3]["train_epoch_losses"], rel=0.0, abs=1e-12)
        assert hist_a[3]["val_metrics"] == pytest.approx(hist_b[3]["val_metrics"], rel=0.0, abs=1e-12)
        assert hist_a[5]["val_metrics"] == pytest.approx(hist_b[5]["val_metrics"], rel=0.0, abs=1e-12)

    if device != "cpu":
        return

    # 3. CPU-only: simulated hard crash after --save-every-steps 2 (global_step=2) + stale history tail -> --resume bitwise parity,
    #    PLUS MultiMAE psfr pretrain SIGTERM mid-epoch --resume bitwise parity!
    class _SimulatedCrash(RuntimeError):
        pass

    ckpt_c = tmp_path / "ckpt_sup_c_cpu.pt"
    crash_calls = 0

    def _crash_on_step2(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal crash_calls
        crash_calls += 1
        if crash_calls == 3:
            raise _SimulatedCrash("hard kill during step 2 after save-every-steps=2 saved step 1")
        return orig_clip(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", _crash_on_step2)
    with pytest.raises(_SimulatedCrash):
        cli_main(_sup_cli(exp_root_a, ckpt_c))
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", orig_clip)
    assert signal.getsignal(signal.SIGUSR1) == prev_usr1
    assert signal.getsignal(signal.SIGTERM) == prev_term

    mid_c = torch.load(ckpt_c, map_location="cpu", weights_only=True)
    assert mid_c["global_step"] == 2
    assert mid_c["epoch"] == 0
    assert mid_c["window_cursor"] == 4
    # Append stale post-checkpoint line to .history.jsonl to verify truncation on mid-epoch --resume
    with companion_history_path(ckpt_c).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"global_step": 2, "epoch": 1, "lr": 999.0}) + "\n")

    assert cli_main(_sup_cli(exp_root_a, ckpt_c) + ["--resume"]) == 0
    saved_c = torch.load(ckpt_c, map_location="cpu", weights_only=True)
    for k in saved_a["model"]:
        torch.testing.assert_close(saved_a["model"][k], saved_c["model"][k], rtol=0.0, atol=0.0)
    hist_c = [json.loads(line) for line in companion_history_path(ckpt_c).read_text().splitlines() if line.strip()]
    assert [r["global_step"] for r in hist_c] == [0, 1, 2, 3, 4, 5]
    assert [r["lr"] for r in hist_c] == pytest.approx([r["lr"] for r in hist_a], rel=0.0, abs=1e-12)

    # 4. MultiMAE psfr pretrain: uninterrupted 6 updates vs SIGTERM during step 2 + deleted completed-window dm_commands -> --resume!
    exp_pre_b = tmp_path / "pre_b_cpu"
    shutil.copytree(exp_root_a, exp_pre_b)

    def _pre_cli(manifest_dir: Path, ckpt: Path) -> list[str]:
        return [
            "psfr",
            "pretrain",
            str(manifest_dir / "train.csv"),
            "--val-manifest",
            str(manifest_dir / "val.csv"),
            "--no-probes",
            "--telemetry-source",
            "probe",
            "--subaperture-pitch-m",
            "0.24757",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--max-targets",
            "4",
            "--grad-accum",
            "2",
            "--save-every-steps",
            "2",
            "--max-steps",
            "6",
            "--warmup-fraction",
            "0.17",
            "--cooldown-fraction",
            "0.34",
            "--seed",
            str(seed),
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpt),
        ]

    pre_a = tmp_path / "ckpt_pre_a.pt"
    pre_b = tmp_path / "ckpt_pre_b.pt"
    assert cli_main(_pre_cli(exp_root_a, pre_a)) == 0

    term_calls = 0

    def _sigterm_on_step2(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal term_calls
        term_calls += 1
        if term_calls == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_clip(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", _sigterm_on_step2)
    assert cli_main(_pre_cli(exp_pre_b, pre_b)) == 0
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", orig_clip)
    assert signal.getsignal(signal.SIGTERM) == prev_term

    mid_pre_b = torch.load(pre_b, map_location="cpu", weights_only=True)
    assert mid_pre_b["global_step"] == 3
    assert mid_pre_b["epoch"] == 0
    assert mid_pre_b["window_cursor"] == 6
    (exp_pre_b / f"exp_{dead_idx}" / "dm_commands.npy").unlink()
    (exp_pre_b / f"exp_{dead_idx}" / "shwfs_frames.npy").unlink()

    assert cli_main(_pre_cli(exp_pre_b, pre_b) + ["--resume"]) == 0
    st_pre_a = torch.load(pre_a, map_location="cpu", weights_only=True)
    st_pre_b = torch.load(pre_b, map_location="cpu", weights_only=True)
    st_pre_stable_a = torch.load(companion_checkpoint_path(pre_a, "stable"), map_location="cpu", weights_only=True)
    st_pre_stable_b = torch.load(companion_checkpoint_path(pre_b, "stable"), map_location="cpu", weights_only=True)
    assert st_pre_stable_a["global_step"] == 4
    assert st_pre_stable_b["global_step"] == 4
    for k in st_pre_a["pretrainer"]:
        torch.testing.assert_close(st_pre_a["pretrainer"][k], st_pre_b["pretrainer"][k], rtol=0.0, atol=0.0)
    _assert_optimizer_state_close(st_pre_a["optimizers"]["muon"], st_pre_b["optimizers"]["muon"], rtol=0.0, atol=0.0)
    _assert_optimizer_state_close(st_pre_a["optimizers"]["adamw"], st_pre_b["optimizers"]["adamw"], rtol=0.0, atol=0.0)
    hist_pre_b = [json.loads(line) for line in companion_history_path(pre_b).read_text().splitlines() if line.strip()]
    assert [r["global_step"] for r in hist_pre_b] == [0, 1, 2, 3, 4, 5]


@pytest.mark.ddp
def test_ddp_sigusr1_mid_epoch_preemption_sync(tmp_path: Path) -> None:
    import socket
    import torch.multiprocessing as mp

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop DDP SIGUSR1 tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0

    # 4 exposures across 2 ranks with grad_accum=1 -> 2 updates/epoch; rank 1 receives SIGUSR1 on step 0!
    for idx in range(4):
        _write_mini_specula_exposure(
            tmp_path / f"ddp_sig_{idx}",
            pupil,
            seed=3300 + idx,
            run_id=f"ddp_sig_run_{idx}",
            with_probe=False,
        )
    train_csv = tmp_path / "ddp_sig_train.csv"
    train_csv.write_text(
        "exposure_dir,max_wind_mps\nddp_sig_0,10.0\nddp_sig_1,11.0\nddp_sig_2,12.0\nddp_sig_3,13.0\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "ddp_sig_pretrain.pt"
    port = _require_loopback_tcp_port()

    args_dict: dict[str, object] = dict(
        manifest=train_csv,
        val_manifest=None,
        no_probes=True,
        checkpoint=ckpt,
        encoder_attention="interleaved",
        max_wind_mps=None,
        subaperture_pitch_m=0.24757,
        cadence_s=0.002,
        command_delay_steps=1,
        mask_fraction=0.75,
        source_dropout=0.15,
        telemetry_source=[],
        max_targets=4,
        dim=16,
        heads=2,
        encoder_pairs=1,
        epochs=2,
        max_steps=None,
        save_every_steps=0,
        lr=2e-4,
        weight_decay=0.05,
        clip_grad=1.0,
        grad_accum=1,
        schedule="wsd",
        warmup_fraction=0.0,
        cooldown_fraction=0.5,
        min_lr_ratio=0.1,
        seed=19,
        device="cpu",
        resume=False,
    )
    mp.spawn(_ddp_sigusr1_worker, args=(2, port, args_dict), nprocs=2, join=True)

    assert ckpt.is_file()
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert saved["global_step"] == 1
    assert saved["epoch"] == 0
    assert saved["window_cursor"] == 1


@pytest.mark.parametrize("device", _available_devices())
def test_psfr_beta1_muon_momentum_lr_range_and_sobol_sweep_array_parity(
    tmp_path: Path, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv
    import json
    import numpy as np
    import ultimate_project.training.psfr_sweep as psfr_sweep
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.training.psfr_runners import run_psfr_pretrain, run_psfr_train
    from ultimate_project.training.psfr_sweep import run_psfr_lr_range

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop sweep tests")

    # Build a miniature indexed .tar dataset (2 train runs x 2 windows = 4 train windows, 1 val run x 2 windows = 2 val windows)
    obs_root = tmp_path / f"obs_sw_{device}"
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    for k in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"sw_run_{k}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[10.0, 16.0],
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=4100 + k,
            include_long_exposures=False,
        )
    idx_dir = tmp_path / f"idx_sw_{device}"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    train_csv = idx_dir / "train.csv"
    val_csv = idx_dir / "val.csv"

    # 1. Verify --beta1 and --muon-momentum propagate into AdamW betas=(beta1, 0.95) and Muon momentum,
    #    persist in checkpoint schedule, and reject mismatched values on --resume!
    pre_ckpt = tmp_path / f"pre_b1_{device}.pt"
    pre_base = [
        "psfr",
        "pretrain",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--no-probes",
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--grad-accum",
        "2",
        "--beta1",
        "0.87",
        "--muon-momentum",
        "0.92",
        "--device",
        device,
        "--checkpoint",
        str(pre_ckpt),
    ]
    pre_st = run_psfr_pretrain(parse_args(pre_base + ["--max-steps", "1"]))
    assert pre_st["schedule"]["beta1"] == pytest.approx(0.87)
    assert pre_st["schedule"]["muon_momentum"] == pytest.approx(0.92)
    assert pre_st["optimizers"]["adamw"]["param_groups"][0]["betas"] == pytest.approx((0.87, 0.95))
    assert pre_st["optimizers"]["muon"]["param_groups"][0]["momentum"] == pytest.approx(0.92)

    sup_ckpt = tmp_path / f"sup_b1_{device}.pt"
    sup_base = [
        "psfr",
        "train",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--no-probes",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--val-queries",
        "4",
        "--grad-accum",
        "2",
        "--beta1",
        "0.86",
        "--muon-momentum",
        "0.91",
        "--max-steps",
        "2",
        "--save-every-steps",
        "1",
        "--device",
        device,
        "--checkpoint",
        str(sup_ckpt),
    ]
    sup_st = run_psfr_train(parse_args(sup_base))
    assert sup_st["schedule"]["beta1"] == pytest.approx(0.86)
    assert sup_st["schedule"]["muon_momentum"] == pytest.approx(0.91)
    assert sup_st["optimizers"]["adamw"]["param_groups"][0]["betas"] == pytest.approx((0.86, 0.95))
    assert sup_st["optimizers"]["muon"]["param_groups"][0]["momentum"] == pytest.approx(0.91)

    if device == "cpu":
        with pytest.raises(ValueError, match="beta1|muon_momentum"):
            run_psfr_pretrain(
                parse_args(
                    [
                        x if x != "0.87" else "0.90"
                        for x in (pre_base + ["--max-steps", "2", "--resume"])
                    ]
                )
            )
        # Mid-run supervised checkpoint rejects --beta1 change on --resume
        sup_mid_ckpt = tmp_path / "sup_mid_b1.pt"
        mid_cli = [x for x in sup_base if x not in (str(sup_ckpt),)]
        mid_cli[mid_cli.index("--checkpoint") + 1 : mid_cli.index("--checkpoint") + 1] = [str(sup_mid_ckpt)]
        # Build clean list replacing checkpoint path
        sup_mid_args = list(sup_base)
        sup_mid_args[sup_mid_args.index("--checkpoint") + 1] = str(sup_mid_ckpt)
        run_psfr_train(parse_args(sup_mid_args))
        # Rewind saved global_step to 1 to test schedule mismatch error on --resume
        s_tmp = torch.load(sup_mid_ckpt, map_location="cpu", weights_only=True)
        s_tmp["global_step"] = 1
        s_tmp["epoch"] = 0
        s_tmp["window_cursor"] = 2
        torch.save(s_tmp, sup_mid_ckpt)
        bad_b1_args = [x if x != "0.86" else "0.90" for x in sup_mid_args] + ["--resume"]
        with pytest.raises(ValueError, match="schedule"):
            run_psfr_train(parse_args(bad_b1_args))

    # 2. psfr lr-range for BOTH --objective pretrain and --objective supervised!
    lrr_pre_dir = tmp_path / f"lrr_pre_{device}"
    assert (
        cli_main(
            [
                "psfr",
                "lr-range",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--objective",
                "pretrain",
                "--subaperture-pitch-m",
                "0.24757",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--max-targets",
                "4",
                "--grad-accum",
                "2",
                "--lr-min",
                "1e-5",
                "--lr-max",
                "1e-3",
                "--lr-test-steps",
                "4",
                "--val-every",
                "2",
                "--device",
                device,
                "--outdir",
                str(lrr_pre_dir),
            ]
        )
        == 0
    )
    pre_csv_rows = list(csv.DictReader((lrr_pre_dir / "psfr_lr_range.csv").open(encoding="utf-8")))
    assert len(pre_csv_rows) == 4
    for col in ("step", "lr", "train_loss", "smooth_train_loss", "spots_loss", "dm_loss", "muon_grad_norm", "adamw_grad_norm", "val_loss"):
        assert col in pre_csv_rows[0]
    for row in pre_csv_rows:
        assert math.isfinite(float(row["train_loss"]))
        assert math.isfinite(float(row["smooth_train_loss"]))
        assert math.isfinite(float(row["muon_grad_norm"])) and float(row["muon_grad_norm"]) > 0.0
        assert math.isfinite(float(row["adamw_grad_norm"])) and float(row["adamw_grad_norm"]) > 0.0
    pre_sugg = json.loads((lrr_pre_dir / "psfr_lr_suggestion.json").read_text(encoding="utf-8"))
    assert pre_sugg["objective"] == "pretrain"
    assert 0.0 < pre_sugg["lr_low"] <= pre_sugg["lr_high"]

    # Live lr-range -> CPU --recompute-only -> psfr sobol-sweep (reading psfr_lr_suggestion.json directly) on every target device
    assert cli_main(["psfr", "lr-range", "--recompute-only", "--outdir", str(lrr_pre_dir)]) == 0
    pre_sugg_recomp = json.loads((lrr_pre_dir / "psfr_lr_suggestion.json").read_text(encoding="utf-8"))
    assert pre_sugg_recomp["objective"] == "pretrain"
    assert pre_sugg_recomp["lr_low"] == pytest.approx(pre_sugg["lr_low"], rel=1e-12)
    assert pre_sugg_recomp["lr_high"] == pytest.approx(pre_sugg["lr_high"], rel=1e-12)
    assert pre_sugg_recomp["anchor_lr"] == pytest.approx(pre_sugg["anchor_lr"], rel=1e-12)
    assert (
        cli_main(
            [
                "psfr",
                "sobol-sweep",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--objective",
                "pretrain",
                "--subaperture-pitch-m",
                "0.24757",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--max-targets",
                "4",
                "--grad-accum",
                "2",
                "--qr-draws",
                "2",
                "--sweep-steps",
                "2",
                "--trial-index",
                "0",
                "--device",
                device,
                "--outdir",
                str(lrr_pre_dir),
            ]
        )
        == 0
    )
    dev_trial0 = json.loads((lrr_pre_dir / "trials" / "trial_0000.json").read_text(encoding="utf-8"))
    assert dev_trial0["diverged"] is False
    assert math.isfinite(float(dev_trial0["val_loss"]))
    assert pre_sugg_recomp["lr_low"] <= float(dev_trial0["lr"]) <= pre_sugg_recomp["lr_high"]
    dev_trace0 = list(csv.DictReader((lrr_pre_dir / "traces" / "trial_0000.csv").open(encoding="utf-8")))
    assert len(dev_trace0) == 2
    for row in dev_trace0:
        assert math.isfinite(float(row["train_loss"]))
        assert math.isfinite(float(row["muon_grad_norm"])) and float(row["muon_grad_norm"]) > 0.0
        assert math.isfinite(float(row["adamw_grad_norm"])) and float(row["adamw_grad_norm"]) > 0.0

    lrr_sup_dir = tmp_path / f"lrr_sup_{device}"
    assert (
        cli_main(
            [
                "psfr",
                "lr-range",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--objective",
                "supervised",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--val-queries",
                "4",
                "--grad-accum",
                "2",
                "--lr-min",
                "5e-5",
                "--lr-max",
                "5e-4",
                "--lr-test-steps",
                "4",
                "--device",
                device,
                "--outdir",
                str(lrr_sup_dir),
            ]
        )
        == 0
    )
    sup_csv_rows = list(csv.DictReader((lrr_sup_dir / "psfr_lr_range.csv").open(encoding="utf-8")))
    assert len(sup_csv_rows) == 4
    for col in ("step", "lr", "train_loss", "smooth_train_loss", "phase_loss", "shape_loss", "flux_loss", "muon_grad_norm", "adamw_grad_norm"):
        assert col in sup_csv_rows[0]
    for row in sup_csv_rows:
        assert math.isfinite(float(row["train_loss"]))
        assert math.isfinite(float(row["smooth_train_loss"]))
        assert math.isfinite(float(row["muon_grad_norm"])) and float(row["muon_grad_norm"]) > 0.0
        assert math.isfinite(float(row["adamw_grad_norm"])) and float(row["adamw_grad_norm"]) > 0.0
    sup_sugg = json.loads((lrr_sup_dir / "psfr_lr_suggestion.json").read_text(encoding="utf-8"))
    assert 0.0 < sup_sugg["lr_low"] <= sup_sugg["lr_high"]

    if device != "cpu":
        return

    # 3. Verify graceful early-stop divergence when clip_psfr_grad_norms raises non-finite RuntimeError!
    orig_clip = psfr_sweep.clip_psfr_grad_norms
    c_idx = 0

    def _diverge_on_step2(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal c_idx
        c_idx += 1
        if c_idx == 3:
            raise RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite")
        return orig_clip(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_sweep, "clip_psfr_grad_norms", _diverge_on_step2)
    div_out = run_psfr_lr_range(
        parse_args(
            [
                "psfr",
                "lr-range",
                str(train_csv),
                "--objective",
                "pretrain",
                "--subaperture-pitch-m",
                "0.24757",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--max-targets",
                "4",
                "--grad-accum",
                "2",
                "--lr-test-steps",
                "5",
                "--device",
                "cpu",
                "--outdir",
                str(tmp_path / "lrr_div"),
            ]
        )
    )
    monkeypatch.setattr(psfr_sweep, "clip_psfr_grad_norms", orig_clip)
    assert div_out["suggestion"]["diverged"] is True
    assert len(div_out["records"]) == 2

    # 4. psfr sobol-sweep: bitwise draw, trace, and summary parity between all-trial sweep vs Slurm-array --trial-index 0..3 + --aggregate-only!
    sobol_all_dir = tmp_path / "sobol_all"
    sobol_arr_dir = tmp_path / "sobol_arr"
    sobol_all_dir.mkdir()
    sobol_arr_dir.mkdir()
    # Seed both outdirs with psfr_lr_suggestion.json produced by psfr lr-range above!
    sugg_bytes = (lrr_sup_dir / "psfr_lr_suggestion.json").read_bytes()
    (sobol_all_dir / "psfr_lr_suggestion.json").write_bytes(sugg_bytes)
    (sobol_arr_dir / "psfr_lr_suggestion.json").write_bytes(sugg_bytes)

    common_sobol = [
        "psfr",
        "sobol-sweep",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--objective",
        "supervised",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--val-queries",
        "4",
        "--grad-accum",
        "2",
        "--qr-draws",
        "4",
        "--sweep-steps",
        "3",
        "--seed",
        "61",
        "--device",
        "cpu",
    ]
    assert cli_main(common_sobol + ["--outdir", str(sobol_all_dir)]) == 0

    # Run --trial-index 2 FIRST to verify zero cross-job file contention (only trial_0002 files written, no summary yet!)
    assert cli_main(common_sobol + ["--trial-index", "2", "--outdir", str(sobol_arr_dir)]) == 0
    assert [p.name for p in sorted((sobol_arr_dir / "trials").glob("*.json"))] == ["trial_0002.json"]
    assert [p.name for p in sorted((sobol_arr_dir / "traces").glob("*.csv"))] == ["trial_0002.csv"]
    assert not (sobol_arr_dir / "psfr_sobol_summary.csv").exists()

    # Complete remaining array indices out of order (3, 0, 1), then run --aggregate-only!
    for t_idx in (3, 0, 1):
        assert cli_main(common_sobol + ["--trial-index", str(t_idx), "--outdir", str(sobol_arr_dir)]) == 0
    assert cli_main(["psfr", "sobol-sweep", "--aggregate-only", "--outdir", str(sobol_arr_dir)]) == 0

    for k in range(4):
        j_all = json.loads((sobol_all_dir / "trials" / f"trial_{k:04d}.json").read_text(encoding="utf-8"))
        j_arr = json.loads((sobol_arr_dir / "trials" / f"trial_{k:04d}.json").read_text(encoding="utf-8"))
        assert j_all == j_arr
        tr_all = (sobol_all_dir / "traces" / f"trial_{k:04d}.csv").read_text(encoding="utf-8")
        tr_arr = (sobol_arr_dir / "traces" / f"trial_{k:04d}.csv").read_text(encoding="utf-8")
        assert tr_all == tr_arr

    sum_all = (sobol_all_dir / "psfr_sobol_summary.csv").read_text(encoding="utf-8")
    sum_arr = (sobol_arr_dir / "psfr_sobol_summary.csv").read_text(encoding="utf-8")
    assert sum_all == sum_arr


def test_psfr_cluster_tar_and_sweeps_end_to_end_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os
    import signal
    import numpy as np
    import ultimate_project.training.psfr_runners as psfr_runners
    from ultimate_project.cli import main as cli_main

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for end-to-end PSFR pipeline integration test")

    obs_root = tmp_path / "obs_e2e"
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0

    # 3 reference + 2 intermediate observations -> disjoint train/val/test .tar manifests + long_exposures .tar
    for k in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"e2e_ref_{k}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[9.0, 14.5],
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=5100 + k,
            include_long_exposures=True,
        )
    for k in range(2):
        _write_synthetic_specula_obs_tree(
            obs_root / "intermediate" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"e2e_inter_{k}",
            campaign="intermediate_profile",
            profile_ids=["good", "moderate"],
            observation_index=k,
            zenith_angle_deg=15.0,
            wind_speed_scale=1.1,
            wind_speed_m_s=[10.5, 16.5],
            interpolation_alpha=0.25 + 0.5 * k,
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=5200 + k,
            include_long_exposures=True,
        )

    # 1. psfr index
    idx_dir = tmp_path / "manifests"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    train_csv = idx_dir / "train.csv"
    val_csv = idx_dir / "val.csv"
    assert (idx_dir / "obs_stats_and_offsets.npz").is_file()

    # 2. psfr lr-range
    sweep_dir = tmp_path / "sweeps"
    assert (
        cli_main(
            [
                "psfr",
                "lr-range",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--objective",
                "supervised",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--val-queries",
                "4",
                "--grad-accum",
                "2",
                "--lr-test-steps",
                "3",
                "--device",
                "cpu",
                "--outdir",
                str(sweep_dir),
            ]
        )
        == 0
    )
    assert (sweep_dir / "psfr_lr_suggestion.json").is_file()

    # 3. psfr sobol-sweep --trial-index 0 + --aggregate-only
    assert (
        cli_main(
            [
                "psfr",
                "sobol-sweep",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--objective",
                "supervised",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--val-queries",
                "4",
                "--grad-accum",
                "2",
                "--qr-draws",
                "2",
                "--sweep-steps",
                "2",
                "--trial-index",
                "0",
                "--device",
                "cpu",
                "--outdir",
                str(sweep_dir),
            ]
        )
        == 0
    )
    assert cli_main(["psfr", "sobol-sweep", "--aggregate-only", "--outdir", str(sweep_dir)]) == 0
    assert (sweep_dir / "psfr_sobol_summary.csv").is_file()

    # 4. psfr pretrain (with --num-workers 2, --val-windows-per-obs 1, --beta1, --muon-momentum)
    pre_ckpt = tmp_path / "runs" / "pretrain.pt"
    assert (
        cli_main(
            [
                "psfr",
                "pretrain",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--val-windows-per-obs",
                "1",
                "--num-workers",
                "2",
                "--subaperture-pitch-m",
                "0.24757",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--max-targets",
                "4",
                "--grad-accum",
                "2",
                "--beta1",
                "0.89",
                "--muon-momentum",
                "0.94",
                "--max-steps",
                "2",
                "--device",
                "cpu",
                "--checkpoint",
                str(pre_ckpt),
            ]
        )
        == 0
    )
    assert pre_ckpt.is_file()

    # 5. psfr train --pretrained-encoder with mid-epoch SIGUSR1 preemption + --resume
    sup_ckpt = tmp_path / "runs" / "supervised.pt"
    sup_cli = [
        "psfr",
        "train",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--val-windows-per-obs",
        "1",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--val-queries",
        "4",
        "--grad-accum",
        "2",
        "--save-every-steps",
        "1",
        "--max-steps",
        "3",
        "--beta1",
        "0.89",
        "--muon-momentum",
        "0.94",
        "--device",
        "cpu",
        "--checkpoint",
        str(sup_ckpt),
    ]
    orig_clip = psfr_runners.clip_psfr_grad_norms
    calls = 0

    def _preempt_first_step(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if calls == 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_clip(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", _preempt_first_step)
    assert cli_main(sup_cli + ["--pretrained-encoder", str(pre_ckpt)]) == 0
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", orig_clip)

    mid_sup = torch.load(sup_ckpt, map_location="cpu", weights_only=True)
    assert mid_sup["global_step"] == 1
    assert cli_main(sup_cli + ["--resume"]) == 0
    fin_sup = torch.load(sup_ckpt, map_location="cpu", weights_only=True)
    assert fin_sup["global_step"] == 3

    # 6. psfr eval
    eval_dir = tmp_path / "eval_out"
    assert (
        cli_main(
            [
                "psfr",
                "eval",
                str(val_csv),
                "--checkpoint",
                str(sup_ckpt),
                "--train-manifest",
                str(train_csv),
                "--output-dir",
                str(eval_dir),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    eval_summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert "by_campaign" in eval_summary["model"]

    # 7. psfr probes (reading .tar exposures AND matching .tar long_exposures!)
    import csv as _csv

    first_val_row = next(_csv.DictReader(val_csv.open(encoding="utf-8")))
    probes_dir = tmp_path / "probe_bundle"
    long_psf_dir = (val_csv.parent / first_val_row["tar_path"]).resolve().parent / "long_exposures"
    assert (
        cli_main(
            [
                "psfr",
                "probes",
                "--checkpoint",
                str(sup_ckpt),
                "--pretrainer-checkpoint",
                str(pre_ckpt),
                "--manifest",
                str(val_csv),
                "--eval-metrics",
                str(eval_dir),
                "--long-psf-dir",
                str(long_psf_dir),
                "--max-stack-windows",
                "2",
                "--output-dir",
                str(probes_dir),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    bundle_manifest = json.loads((probes_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert bundle_manifest["is_preview"] is False

    # 8. psfr render-paper
    figs_dir = tmp_path / "figures"
    comp_dir = tmp_path / "companion_bundle"
    assert (
        cli_main(
            [
                "psfr",
                "render-paper",
                str(probes_dir),
                "--output-dir",
                str(figs_dir),
                "--companion-dir",
                str(comp_dir),
                "--dpi",
                "72",
                "--video-dpi",
                "72",
                "--max-video-frames",
                "2",
            ]
        )
        == 0
    )
    assert len(list(figs_dir.glob("*.pdf"))) == 8
    assert len(list(figs_dir.glob("*.png"))) == 8
    assert (comp_dir / "companion_manifest.json").is_file()


def _ddp_reduce_scalar_worker(rank: int, world_size: int, port: int, out_file: Path) -> None:
    import json
    import os
    import torch.distributed as dist
    from ultimate_project.training.psfr_sweep import _reduce_scalar_mean

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        val = float("inf") if rank == 0 else 1.25
        res = _reduce_scalar_mean(val, torch.device("cpu"), True, world_size)
        dist.barrier()
        if rank == 0:
            out_file.write_text(json.dumps({"finite": math.isfinite(res)}), encoding="utf-8")
    finally:
        dist.destroy_process_group()
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


@pytest.mark.ddp
def test_ddp_sweep_reduce_scalar_mean_nonfinite_asymmetric_ranks(tmp_path: Path) -> None:
    import json
    import torch.multiprocessing as mp

    port = _require_loopback_tcp_port()

    out_file = tmp_path / "ddp_reduce_out.json"
    mp.spawn(_ddp_reduce_scalar_worker, args=(2, port, out_file), nprocs=2, join=True)
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["finite"] is False


def test_round1_regressions_pretrain_resume_mid_epoch_branch_sobol_pretrain_and_fd_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import json
    import os
    import signal
    import numpy as np
    import ultimate_project.training.psfr_runners as psfr_runners
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.data.specula import (
        SpeculaSupervisedDataset,
        build_specula_dataloader,
        exposure_pupil,
        read_exposures,
        read_supervised_exposures,
        training_phase_rms,
        training_scales,
    )
    from ultimate_project.training.psfr_runners import run_psfr_pretrain, run_psfr_train
    from ultimate_project.training.psfr_telemetry import companion_history_path

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop regression tests")

    # 1. Zero-tar-touch subset sufficient stats + multi-epoch DataLoader(num_workers=2) FD stability!
    obs_root = tmp_path / "obs_r1"
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    for k in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"r1_run_{k}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[10.0, 15.0],
            num_windows=4,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=6100 + k,
            include_long_exposures=False,
        )
    idx_dir = tmp_path / "idx_r1"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    train_csv = idx_dir / "train.csv"
    val_csv = idx_dir / "val.csv"

    train_sup_all = read_supervised_exposures(train_csv)
    pupil_f32 = exposure_pupil(train_sup_all[0])

    # Multi-epoch num_workers=2 FD non-leak check over 5 epochs (1 warmup + 4 measured)
    def _open_fd_count() -> int:
        for fd_dir in ("/dev/fd", "/proc/self/fd"):
            if os.path.isdir(fd_dir):
                try:
                    return len(os.listdir(fd_dir))
                except OSError:
                    pass
        return 0

    ds_w = SpeculaSupervisedDataset(train_sup_all[:4], pupil_f32, [], 702, seed=19, epoch=0, num_fields=4)
    _ = list(build_specula_dataloader(ds_w, num_workers=2, device="cpu"))
    gc.collect()
    fd_base = _open_fd_count()
    for ep in range(1, 5):
        ds_ep = SpeculaSupervisedDataset(train_sup_all[:4], pupil_f32, [], 702, seed=19, epoch=ep, num_fields=4)
        items_ep = list(build_specula_dataloader(ds_ep, num_workers=2, device="cpu"))
        assert len(items_ep) == 4
        del items_ep, ds_ep
    gc.collect()
    fd_after = _open_fd_count()
    if fd_base > 0:
        assert fd_after <= fd_base + 2, f"FD leak detected across worker epochs: {fd_base} -> {fd_after}"

    # psfr sobol-sweep --objective pretrain (--trial-index + --aggregate-only vs all-trial bitwise parity)
    pre_sobol_all = tmp_path / "pre_sobol_all"
    pre_sobol_arr = tmp_path / "pre_sobol_arr"
    common_pre_sobol = [
        "psfr",
        "sobol-sweep",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--objective",
        "pretrain",
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--grad-accum",
        "2",
        "--qr-draws",
        "3",
        "--sweep-steps",
        "2",
        "--qr-lr-min",
        "5e-5",
        "--qr-lr-max",
        "5e-4",
        "--seed",
        "71",
        "--device",
        "cpu",
    ]
    assert cli_main(common_pre_sobol + ["--outdir", str(pre_sobol_all)]) == 0
    for t_i in (2, 0, 1):
        assert cli_main(common_pre_sobol + ["--trial-index", str(t_i), "--outdir", str(pre_sobol_arr)]) == 0
    assert cli_main(["psfr", "sobol-sweep", "--aggregate-only", "--outdir", str(pre_sobol_arr)]) == 0
    for t_i in range(3):
        assert (
            (pre_sobol_all / "traces" / f"trial_{t_i:04d}.csv").read_text(encoding="utf-8")
            == (pre_sobol_arr / "traces" / f"trial_{t_i:04d}.csv").read_text(encoding="utf-8")
        )
    assert (
        (pre_sobol_all / "psfr_sobol_summary.csv").read_text(encoding="utf-8")
        == (pre_sobol_arr / "psfr_sobol_summary.csv").read_text(encoding="utf-8")
    )

    # Zero-tar-touch check: subset of train.csv computes exact scales & phase_rms AFTER unlinking every .tar shard!
    subset_pre = read_exposures(train_csv)[:3]
    subset_sup = read_supervised_exposures(train_csv)[:3]
    scales_before = training_scales(subset_pre, [], 702)
    rms_before = training_phase_rms(subset_sup, pupil_f32)
    unlinked_tars = 0
    for tar_f in obs_root.rglob("*.tar"):
        tar_f.unlink()
        unlinked_tars += 1
    assert unlinked_tars >= 3
    scales_after = training_scales(subset_pre, [], 702)
    rms_after = training_phase_rms(subset_sup, pupil_f32)
    torch.testing.assert_close(scales_after["dm"], scales_before["dm"], rtol=0.0, atol=0.0)
    assert rms_after == pytest.approx(rms_before, rel=0.0, abs=1e-12)

    # 2. Item 3 regression: run_psfr_pretrain --resume schedule / grad_accum / world_size / mid-epoch horizon guards!
    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    exp_dir = tmp_path / "r1_exps"
    for i in range(8):
        _write_mini_supervised_specula_exposure(
            exp_dir / f"exp_{i}",
            pupil,
            seed=6200 + i,
            run_id=f"r1_exp_{i}",
            with_probe=False,
        )
    _write_mini_supervised_specula_exposure(exp_dir / "val_0", pupil, seed=6300, run_id="r1_val_0", with_probe=False)
    (exp_dir / "train.csv").write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"exp_{i},12.0" for i in range(8)]) + "\n",
        encoding="utf-8",
    )
    (exp_dir / "val.csv").write_text("exposure_dir,max_wind_mps\nval_0,11.0\n", encoding="utf-8")

    pre_mid_ckpt = tmp_path / "pre_mid_guard.pt"
    pre_guard_base = [
        "psfr",
        "pretrain",
        str(exp_dir / "train.csv"),
        "--no-probes",
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--device",
        "cpu",
        "--checkpoint",
        str(pre_mid_ckpt),
    ]
    orig_clip = psfr_runners.clip_psfr_grad_norms
    calls = 0

    def _sigusr1_step0(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if calls == 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_clip(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", _sigusr1_step0)
    run_psfr_pretrain(parse_args(pre_guard_base + ["--grad-accum", "2", "--lr", "2e-4", "--epochs", "2"]))
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", orig_clip)

    saved_mid_pre = torch.load(pre_mid_ckpt, map_location="cpu", weights_only=True)
    assert saved_mid_pre["epoch"] == 0
    assert saved_mid_pre["window_cursor"] == 2
    assert saved_mid_pre["global_step"] == 1
    assert saved_mid_pre["schedule"]["updates_per_epoch"] == 4
    assert saved_mid_pre["schedule"]["effective_batch"] == 2

    # Changing --grad-accum, --lr, or mid-epoch --epochs / --max-steps MUST fail fast!
    for bad_extra in (
        ["--grad-accum", "4", "--lr", "2e-4", "--epochs", "2", "--resume"],
        ["--grad-accum", "2", "--lr", "9e-4", "--epochs", "2", "--resume"],
        ["--grad-accum", "2", "--lr", "2e-4", "--epochs", "3", "--resume"],
        ["--grad-accum", "2", "--lr", "2e-4", "--max-steps", "10", "--resume"],
    ):
        with pytest.raises(ValueError):
            run_psfr_pretrain(parse_args(pre_guard_base + bad_extra))

    # Simulate world_size change (effective_batch=4 saved vs 2 requested) -> rejected!
    tampered_ws = tmp_path / "pre_mid_ws.pt"
    ws_state = dict(saved_mid_pre)
    ws_sched = dict(saved_mid_pre["schedule"])
    ws_sched["effective_batch"] = 4
    ws_state["schedule"] = ws_sched
    torch.save(ws_state, tampered_ws)
    ws_base = list(pre_guard_base)
    ws_base[ws_base.index("--checkpoint") + 1] = str(tampered_ws)
    with pytest.raises(ValueError, match="world_size|schedule"):
        run_psfr_pretrain(parse_args(ws_base + ["--grad-accum", "2", "--lr", "2e-4", "--epochs", "2", "--resume"]))

    # 3. Item 4 regression: run_psfr_train --branch-from mid-epoch .stable.pt and mid-epoch --max-steps .pt
    #    preserves first-half epoch_train_totals and emits exactly ONE epoch_end=True per completed epoch!
    def _sup_branch_cli(ckpt: Path) -> list[str]:
        return [
            "psfr",
            "train",
            str(exp_dir / "train.csv"),
            "--val-manifest",
            str(exp_dir / "val.csv"),
            "--no-probes",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--phase-depth",
            "1",
            "--psf-depth",
            "1",
            "--val-queries",
            "4",
            "--grad-accum",
            "2",
            "--warmup-fraction",
            "0.0",
            "--cooldown-fraction",
            "0.2",
            "--seed",
            "53",
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpt),
        ]

    # Reference uninterrupted 8-step run (2 complete epochs of 4 updates; cooldown_start = 8 - round(1.6) = 6)
    ref8_ckpt = tmp_path / "sup_ref8.pt"
    assert cli_main(_sup_branch_cli(ref8_ckpt) + ["--max-steps", "8"]) == 0
    ref8_hist = [json.loads(line) for line in companion_history_path(ref8_ckpt).read_text().splitlines() if line.strip()]

    # Case 4a: --max-steps 7 saves .stable.pt mid-epoch at (epoch=1, window_cursor=4, global_step=6); branch to --max-steps 8!
    src7_ckpt = tmp_path / "sup_src7.pt"
    assert cli_main(_sup_branch_cli(src7_ckpt) + ["--max-steps", "7"]) == 0
    src7_stable = companion_checkpoint_path(src7_ckpt, "stable")
    st_stable = torch.load(src7_stable, map_location="cpu", weights_only=True)
    assert st_stable["epoch"] == 1
    assert st_stable["window_cursor"] == 4
    assert st_stable["global_step"] == 6

    br_from_stable = tmp_path / "sup_br_stable8.pt"
    assert cli_main(_sup_branch_cli(br_from_stable) + ["--branch-from", str(src7_stable), "--max-steps", "8"]) == 0
    br_stable_hist = [
        json.loads(line) for line in companion_history_path(br_from_stable).read_text().splitlines() if line.strip()
    ]
    assert [r["global_step"] for r in br_stable_hist] == list(range(8))
    assert [r["global_step"] for r in br_stable_hist if r.get("epoch_end")] == [3, 7]
    assert br_stable_hist[7]["train_epoch_losses"] == pytest.approx(ref8_hist[7]["train_epoch_losses"], rel=0.0, abs=1e-12)

    # Case 4b: --max-steps 6 saves mid-epoch horizon end at (epoch=1, window_cursor=4, global_step=6) with horizon_end=True;
    # branching to --max-steps 8 (with cooldown_fraction=0.0 so both stay on plateau at steps 4..5) strips step 5's
    # mid-epoch summary and emits a single epoch=2 epoch_end=True at step 7!
    plateau6_ckpt = tmp_path / "sup_plat6.pt"
    plat_cli_6 = [x if x != "0.2" else "0.0" for x in _sup_branch_cli(plateau6_ckpt)] + ["--max-steps", "6"]
    assert cli_main(plat_cli_6) == 0
    plat6_hist = [json.loads(line) for line in companion_history_path(plateau6_ckpt).read_text().splitlines() if line.strip()]
    assert plat6_hist[5].get("horizon_end") is True
    assert "epoch_end" not in plat6_hist[5]

    br_plat8 = tmp_path / "sup_br_plat8.pt"
    plat_cli_8 = [x if x != "0.2" else "0.0" for x in _sup_branch_cli(br_plat8)] + [
        "--branch-from",
        str(plateau6_ckpt),
        "--max-steps",
        "8",
    ]
    assert cli_main(plat_cli_8) == 0
    br_plat8_hist = [json.loads(line) for line in companion_history_path(br_plat8).read_text().splitlines() if line.strip()]
    assert [r["global_step"] for r in br_plat8_hist] == list(range(8))
    assert "horizon_end" not in br_plat8_hist[5]
    assert "val_metrics" not in br_plat8_hist[5]
    assert [r["global_step"] for r in br_plat8_hist if r.get("epoch_end")] == [3, 7]
    assert sum(1 for r in br_plat8_hist if r["epoch"] == 2 and r.get("epoch_end")) == 1


def test_psfr_summary_writer_and_probe_figures_unit_and_leak_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.image as mimage
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import torch.utils.tensorboard as torch_tb
    from ultimate_project.training.psfr_telemetry import (
        PRETRAIN_PROBE_FIGURE_TAG,
        PSFR_TB_LOG10_EPS,
        SUPERVISED_PROBE_FIGURE_TAG,
        _capture_pretrain_probe,
        _capture_supervised_probe,
        create_psfr_summary_writer,
        extract_pretrain_probe_scalars,
        extract_supervised_probe_scalars,
        log_pretrain_probe_to_tensorboard,
        log_supervised_probe_to_tensorboard,
        render_pretrain_probe_figure,
        render_supervised_probe_figure,
        resolve_psfr_purge_step,
    )

    # 1. Lazy import & fail-fast ImportError on all ranks when tensorboard is blocked
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setitem(sys.modules, "tensorboard", None)
        mp_ctx.setitem(sys.modules, "torch.utils.tensorboard", None)
        assert create_psfr_summary_writer(None, is_rank_zero=True) is None
        assert create_psfr_summary_writer(None, is_rank_zero=False) is None
        blocked_dir = tmp_path / "tb_blocked"
        for is_r0 in (True, False):
            with pytest.raises(ImportError, match="tensorboard"):
                create_psfr_summary_writer(blocked_dir, is_rank_zero=is_r0)
        assert not blocked_dir.exists()

    # 2. Rank-0-only directory/file creation & strict purge_step gating (never purge_step=0!)
    assert resolve_psfr_purge_step(resume=False, start_global_step=0) is None
    assert resolve_psfr_purge_step(resume=True, start_global_step=0) is None
    assert resolve_psfr_purge_step(resume=False, start_global_step=8) is None
    assert resolve_psfr_purge_step(resume=True, start_global_step=8) == 8
    with pytest.raises(ValueError):
        resolve_psfr_purge_step(resume=True, start_global_step=-1)

    rank1_dir = tmp_path / "tb_rank1_untouched"
    assert create_psfr_summary_writer(rank1_dir, is_rank_zero=False, resume=True, start_global_step=5) is None
    assert not rank1_dir.exists()

    recorded_kwargs: list[dict[str, object]] = []

    class _SpyWriter:
        def __init__(self, **kwargs: object) -> None:
            recorded_kwargs.append(dict(kwargs))

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(torch_tb, "SummaryWriter", _SpyWriter)
        create_psfr_summary_writer(tmp_path / "s_fresh", is_rank_zero=True)
        create_psfr_summary_writer(tmp_path / "s_res0", is_rank_zero=True, resume=True, start_global_step=0)
        create_psfr_summary_writer(tmp_path / "s_branch", is_rank_zero=True, resume=False, start_global_step=6)
        create_psfr_summary_writer(tmp_path / "s_p0", is_rank_zero=True, purge_step=0)
        create_psfr_summary_writer(tmp_path / "s_res6", is_rank_zero=True, resume=True, start_global_step=6)
        create_psfr_summary_writer(tmp_path / "s_p9", is_rank_zero=True, purge_step=9)

    assert recorded_kwargs == [
        {"log_dir": str(tmp_path / "s_fresh")},
        {"log_dir": str(tmp_path / "s_res0")},
        {"log_dir": str(tmp_path / "s_branch")},
        {"log_dir": str(tmp_path / "s_p0")},
        {"log_dir": str(tmp_path / "s_res6"), "purge_step": 6},
        {"log_dir": str(tmp_path / "s_p9"), "purge_step": 9},
    ]

    # 3. Capture genuine miniature supervised and pretrain probes and verify figure dtypes, units, eps=1e-12, and leak safety
    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    probe_exp = tmp_path / "probe_exp"
    _write_mini_supervised_specula_exposure(
        probe_exp,
        pupil,
        seed=7401,
        run_id="probe_fig_run",
        with_probe=True,
    )
    cfg = ExposureConfig(
        dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
    )
    sup_model = PSFReconstructionTransformer(
        pupil,
        cfg,
        telemetry_adapters={"probe": TelemetryAdapter(3, cfg.dim)},
    )
    pre_model = TubeMaskPretrainer(PSFReconstructionTransformer(pupil, cfg), command_scale=1.0)
    pupil_np = pupil.numpy()

    sup_probe = _capture_supervised_probe(
        sup_model,
        probe_exp,
        pupil_np,
        ["probe"],
        cfg.modes,
        cadence_s=0.002,
        command_delay_steps=1,
        command_mode="real",
        step_idx=12,
        epoch_one_based=2,
        lr=1.5e-4,
        schedule_phase="cooldown",
        device=torch.device("cpu"),
    )
    pre_probe = _capture_pretrain_probe(
        pre_model,
        probe_exp,
        14.0,
        pupil_np,
        [],
        cfg.modes,
        subaperture_pitch_m=0.24757,
        cadence_s=0.002,
        command_delay_steps=1,
        mask_fraction=0.75,
        source_dropout=0.15,
        max_targets=4,
        seed=19,
        step_idx=7,
        epoch_one_based=1,
        lr=2.0e-4,
        schedule_phase="warmup",
        device=torch.device("cpu"),
    )
    assert sup_probe["phase_pred_mid_j_rad"].dtype == np.float16
    assert sup_probe["phase_true_mid_j_rad"].dtype == np.float16
    assert sup_probe["psf_pred_panel"].dtype == np.float32
    assert sup_probe["psf_true_panel"].dtype == np.float32
    assert pre_probe["spot_frame_true_electrons"].dtype == np.float16
    assert pre_probe["dm_true_opd_nm"].dtype == np.float16

    # Verify float32 PSF panels preserve faint positive halo intensities below float16 underflow (< 2.98e-8 down to 1e-12).
    halo_probe = dict(sup_probe)
    halo_psf = np.asarray(sup_probe["psf_true_panel"], dtype=np.float32).copy()
    halo_psf[..., 0, 0] = 1e-12
    halo_psf[..., 0, 1] = 1e-9
    halo_probe["psf_true_panel"] = halo_psf
    halo_npz = tmp_path / "halo_check.npz"
    np.savez_compressed(halo_npz, **halo_probe)
    with np.load(halo_npz, allow_pickle=False) as loaded_halo:
        assert loaded_halo["psf_true_panel"].dtype == np.float32
        assert loaded_halo["psf_pred_panel"].dtype == np.float32
        assert float(loaded_halo["psf_true_panel"][..., 0, 0].min()) == pytest.approx(1e-12, rel=1e-5, abs=0.0)
        assert float(loaded_halo["psf_true_panel"][..., 0, 1].min()) == pytest.approx(1e-9, rel=1e-5, abs=0.0)

    def _collect_fig_strings(fig_obj) -> str:
        chunks: list[str] = []
        if getattr(fig_obj, "_suptitle", None) is not None:
            chunks.append(fig_obj._suptitle.get_text())
        for ax in fig_obj.axes:
            chunks.append(ax.get_title())
            chunks.append(ax.get_xlabel())
            chunks.append(ax.get_ylabel())
            chunks.extend(t.get_text() for t in ax.get_xticklabels())
            chunks.extend(t.get_text() for t in ax.get_yticklabels())
            chunks.extend(t.get_text() for t in ax.texts)
            leg = ax.get_legend()
            if leg is not None:
                chunks.extend(t.get_text() for t in leg.get_texts())
        return "\n".join(chunks)

    fignums_before = list(plt.get_fignums())

    # Supervised figure inspection + zero/negative float32 PSF log10 eps=1e-12 guard
    sup_zero_psf = dict(sup_probe)
    sup_zero_psf["psf_pred_panel"] = np.zeros_like(sup_probe["psf_pred_panel"], dtype=np.float32)
    sup_zero_psf["psf_true_panel"] = np.full_like(sup_probe["psf_true_panel"], -1e-4, dtype=np.float32)
    fig_sup = render_supervised_probe_figure(sup_zero_psf)
    try:
        assert isinstance(fig_sup.canvas, FigureCanvasAgg)
        sup_text = _collect_fig_strings(fig_sup)
        for token in ("1250 nm", "2200 nm", "rad", "lam/D", "2.44", "16.0", "dex", "u/(D/lam)", "7.92223"):
            assert token in sup_text, f"Missing physical label {token!r} in supervised figure"
        assert "SPECULA" not in sup_text
        sup_images = [child for ax in fig_sup.axes for child in ax.get_children() if isinstance(child, mimage.AxesImage)]
        assert len(sup_images) == 4
        for img in sup_images:
            arr = np.asarray(img.get_array())
            assert arr.dtype == np.float32
            assert np.all(np.isfinite(arr))
        # PSF mosaic panel (4th AxesImage) clamped cleanly to log10(1e-12) == -12.0
        psf_arr = np.asarray(sup_images[3].get_array())
        assert np.allclose(psf_arr, math.log10(PSFR_TB_LOG10_EPS), atol=1e-5)
    finally:
        plt.close(fig_sup)
    assert list(plt.get_fignums()) == fignums_before

    # Pretrain figure inspection
    fig_pre = render_pretrain_probe_figure(pre_probe)
    try:
        assert isinstance(fig_pre.canvas, FigureCanvasAgg)
        pre_text = _collect_fig_strings(fig_pre)
        for token in ("700 nm", "electrons", "nm", "OPD", "100%"):
            assert token in pre_text, f"Missing physical label {token!r} in pretrain figure"
        assert "SPECULA" not in pre_text
        pre_images = [child for ax in fig_pre.axes for child in ax.get_children() if isinstance(child, mimage.AxesImage)]
        assert len(pre_images) == 4
        for img in pre_images:
            arr = np.asarray(img.get_array())
            assert arr.dtype == np.float32
            assert np.all(np.isfinite(arr))
    finally:
        plt.close(fig_pre)
    assert list(plt.get_fignums()) == fignums_before

    # 4. EventAccumulator round-trip via create_psfr_summary_writer + figure leak safety on error!
    tb_dir = tmp_path / "tb_unit_events"
    writer = create_psfr_summary_writer(tb_dir, is_rank_zero=True)
    assert writer is not None
    try:
        log_supervised_probe_to_tensorboard(writer, sup_probe)
        log_pretrain_probe_to_tensorboard(writer, pre_probe)
        writer.flush()
    finally:
        writer.close()
    assert list(plt.get_fignums()) == fignums_before

    ea = EventAccumulator(str(tb_dir), size_guidance={"images": 0, "scalars": 0})
    ea.Reload()
    tags = ea.Tags()
    assert SUPERVISED_PROBE_FIGURE_TAG in tags["images"]
    assert PRETRAIN_PROBE_FIGURE_TAG in tags["images"]
    assert tags["histograms"] == []
    assert tags.get("distributions", []) == []
    assert tags.get("compressedHistograms", []) == []
    for tag in extract_supervised_probe_scalars(sup_probe):
        assert tag in tags["scalars"]
        events = ea.Scalars(tag)
        assert len(events) == 1 and events[0].step == 12 and math.isfinite(events[0].value)
    for tag in extract_pretrain_probe_scalars(pre_probe):
        assert tag in tags["scalars"]
        events = ea.Scalars(tag)
        assert len(events) == 1 and events[0].step == 7 and math.isfinite(events[0].value)

    # Error leak safety: raising inside writer.add_figure AND raising inside render_*_probe_figure!
    class _FailingAddFigureWriter:
        def add_scalar(self, *_args: object, **_kwargs: object) -> None:
            pass

        def add_figure(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("simulated add_figure failure")

    for fn, payload in (
        (log_supervised_probe_to_tensorboard, sup_probe),
        (log_pretrain_probe_to_tensorboard, pre_probe),
    ):
        with pytest.raises(RuntimeError, match="simulated add_figure failure"):
            fn(_FailingAddFigureWriter(), payload)
        assert list(plt.get_fignums()) == fignums_before

    bad_sup = dict(sup_probe)
    bad_sup["phase_pred_mid_j_rad"] = np.zeros((8, 8), dtype=np.float16)
    with pytest.raises(ValueError):
        render_supervised_probe_figure(bad_sup)
    assert list(plt.get_fignums()) == fignums_before

    def _fail_suptitle(_self: object, *_a: object, **_k: object) -> None:
        raise RuntimeError("mid-render suptitle failure")

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(Figure, "suptitle", _fail_suptitle)
        with pytest.raises(RuntimeError, match="mid-render suptitle failure"):
            render_supervised_probe_figure(sup_probe)
        assert list(plt.get_fignums()) == fignums_before
        with pytest.raises(RuntimeError, match="mid-render suptitle failure"):
            render_pretrain_probe_figure(pre_probe)
        assert list(plt.get_fignums()) == fignums_before

    # Subprocess check: pre-imported matplotlib.pyplot + unset MPLCONFIGDIR still yields FigureCanvasAgg & per-UID MPLCONFIGDIR!
    # Isolate HOME / XDG_* into writable tmp dirs so matplotlib never falls back to its own mkdtemp MPLCONFIGDIR
    # (which it exports into os.environ when ~/.matplotlib is read-only, e.g. in sandboxes).
    sub_env = os.environ.copy()
    sub_env.pop("MPLCONFIGDIR", None)
    sub_home = tmp_path / "sub_home"
    for sub_dir in (sub_home, sub_home / ".config", sub_home / ".cache"):
        sub_dir.mkdir(parents=True, exist_ok=True)
    sub_env["HOME"] = str(sub_home)
    sub_env["XDG_CONFIG_HOME"] = str(sub_home / ".config")
    sub_env["XDG_CACHE_HOME"] = str(sub_home / ".cache")
    src_str = str(REPO_ROOT / "src")
    sub_env["PYTHONPATH"] = (
        f"{src_str}{os.pathsep}{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else src_str
    )
    sub_code = """
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from ultimate_project.training.psfr_telemetry import (
    _default_mplconfigdir,
    render_pretrain_probe_figure,
    render_supervised_probe_figure,
)

uid_str = str(getattr(os, "getuid", os.getpid)())
expected_mpl = _default_mplconfigdir()
assert expected_mpl.endswith(f"mpl_psfr_tb_{uid_str}")
# If matplotlib itself already exported a fallback MPLCONFIGDIR at import time, setdefault must preserve it.
ambient_mpl = os.environ.get("MPLCONFIGDIR")
expected_after = ambient_mpl if ambient_mpl is not None else expected_mpl

pre_fig = render_pretrain_probe_figure({
    "visible_spot_mask_mid": np.ones((4, 4), dtype=np.uint8),
    "spot_frame_true_electrons": np.zeros((28, 28), dtype=np.float16),
    "spot_frame_recon_electrons": np.zeros((28, 28), dtype=np.float16),
    "dm_true_opd_nm": np.zeros((4, 8), dtype=np.float16),
    "dm_recon_dropout_opd_nm": np.zeros((4, 8), dtype=np.float16),
})
assert os.environ.get("MPLCONFIGDIR") == expected_after
assert isinstance(pre_fig.canvas, FigureCanvasAgg)
plt.close(pre_fig)

sup_fig = render_supervised_probe_figure({
    "phase_true_mid_j_rad": np.zeros((16, 16), dtype=np.float16),
    "phase_pred_mid_j_rad": np.zeros((16, 16), dtype=np.float16),
    "psf_true_panel": np.zeros((2, 2, 16, 16), dtype=np.float32),
    "psf_pred_panel": np.zeros((2, 2, 16, 16), dtype=np.float32),
    "radial_bin_centers_lam_d": np.linspace(0.5, 20.0, 8, dtype=np.float32),
    "radial_dex_j": np.zeros(8, dtype=np.float32),
    "radial_dex_k": np.zeros(8, dtype=np.float32),
    "mtf_bin_centers_u_norm": np.linspace(0.0, 1.0, 8, dtype=np.float32),
    "mtf_true_on_axis_j": np.ones(8, dtype=np.float32),
    "mtf_pred_on_axis_j": np.ones(8, dtype=np.float32),
    "mtf_rel_error_j": np.zeros(8, dtype=np.float32),
})
assert isinstance(sup_fig.canvas, FigureCanvasAgg)
plt.close(sup_fig)
assert list(plt.get_fignums()) == []
"""
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        cwd=REPO_ROOT,
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"


def _ddp_tb_runner_worker(
    rank: int,
    world_size: int,
    port: int,
    mode: str,
    args_dict: dict[str, object],
    per_rank_tb_root: Path | None,
) -> None:
    import argparse
    import os
    import ultimate_project.training.psfr_runners as psfr_runners

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    local_args = dict(args_dict)
    if per_rank_tb_root is not None:
        local_args["tb_logdir"] = per_rank_tb_root / f"rank_{rank}"
    try:
        ns = argparse.Namespace(**local_args)
        if mode == "pretrain":
            psfr_runners.run_psfr_pretrain(ns)
        else:
            psfr_runners.run_psfr_train(ns)
    finally:
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


def test_psfr_pretrain_and_train_tensorboard_streaming_resume_branch_and_zero_extra_forwards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json
    import os
    import signal
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.models.psfr import FieldPSFDecoder, InterleavedExposureEncoder
    import ultimate_project.training.psfr_runners as psfr_runners
    from ultimate_project.training.psfr_telemetry import (
        PRETRAIN_PROBE_FIGURE_TAG,
        SUPERVISED_PROBE_FIGURE_TAG,
        companion_history_path,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop TensorBoard runner tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    exp_root = tmp_path / "tb_runner_exps"
    for idx in range(4):
        _write_mini_supervised_specula_exposure(
            exp_root / f"train_{idx}",
            pupil,
            seed=8100 + idx,
            run_id=f"tb_train_run_{idx}",
            with_probe=True,
        )
    for v_idx in range(3):
        _write_mini_supervised_specula_exposure(
            exp_root / f"val_{v_idx}",
            pupil,
            seed=8200 + v_idx,
            run_id=f"tb_val_run_{v_idx}",
            with_probe=True,
        )
    pre_train_csv = exp_root / "pre_train.csv"
    pre_train_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"train_{i},14.0" for i in range(4)]) + "\n",
        encoding="utf-8",
    )
    pre_val_csv = exp_root / "pre_val.csv"
    pre_val_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"val_{i},13.0" for i in range(3)]) + "\n",
        encoding="utf-8",
    )
    sup_train_csv = exp_root / "sup_train.csv"
    sup_train_csv.write_text(
        "\n".join(["exposure_dir"] + [f"train_{i}" for i in range(4)]) + "\n",
        encoding="utf-8",
    )
    sup_val_csv = exp_root / "sup_val.csv"
    sup_val_csv.write_text("exposure_dir\nval_0\nval_1\n", encoding="utf-8")

    def _reload_ea(logdir: Path) -> EventAccumulator:
        ea = EventAccumulator(str(logdir), size_guidance={"images": 0, "scalars": 0})
        ea.Reload()
        return ea

    def _assert_zero_histograms_or_param_grad_tags(ea: EventAccumulator) -> None:
        tags = ea.Tags()
        assert tags["histograms"] == []
        assert tags.get("distributions", []) == []
        assert tags.get("compressedHistograms", []) == []
        for cat_values in tags.values():
            if isinstance(cat_values, list):
                for tag_name in cat_values:
                    assert not str(tag_name).startswith(("params/", "grads/"))

    def _dir_sha256_snapshot(directory: Path) -> dict[str, str]:
        return {
            p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*"))
            if p.is_file()
        }

    # ------------------------------------------------------------------
    # 1. Zero extra forward passes check (psfr pretrain & psfr train with probes ON: no-TB vs with-TB)
    # ------------------------------------------------------------------
    def _pre_cli(ckpt: Path, tb_dir: Path | None = None, *, no_probes: bool = False) -> list[str]:
        cmd = [
            "psfr",
            "pretrain",
            str(pre_train_csv),
            "--val-manifest",
            str(pre_val_csv),
            "--telemetry-source",
            "probe",
            "--subaperture-pitch-m",
            "0.24757",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--max-targets",
            "4",
            "--grad-accum",
            "2",
            "--epochs",
            "2",
            "--warmup-fraction",
            "0.25",
            "--cooldown-fraction",
            "0.5",
            "--seed",
            "31",
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpt),
        ]
        if no_probes:
            cmd.append("--no-probes")
        if tb_dir is not None:
            cmd.extend(["--tb-logdir", str(tb_dir)])
        return cmd

    def _sup_cli(
        ckpt: Path,
        tb_dir: Path | None = None,
        *,
        no_probes: bool = False,
        consistency_weight: float = 0.0,
    ) -> list[str]:
        cmd = [
            "psfr",
            "train",
            str(sup_train_csv),
            "--val-manifest",
            str(sup_val_csv),
            "--telemetry-source",
            "probe",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--phase-depth",
            "1",
            "--psf-depth",
            "1",
            "--val-queries",
            "4",
            "--grad-accum",
            "2",
            "--epochs",
            "2",
            "--warmup-fraction",
            "0.25",
            "--cooldown-fraction",
            "0.5",
            "--consistency-weight",
            str(consistency_weight),
            "--seed",
            "41",
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpt),
        ]
        if no_probes:
            cmd.append("--no-probes")
        if tb_dir is not None:
            cmd.extend(["--tb-logdir", str(tb_dir)])
        return cmd

    enc_calls: list[int] = [0]
    orig_enc_forward = InterleavedExposureEncoder.forward

    def _counting_enc_forward(self, *f_args, **f_kwargs):  # type: ignore[no-untyped-def]
        enc_calls[0] += 1
        return orig_enc_forward(self, *f_args, **f_kwargs)

    psf_dec_calls: list[int] = [0]
    orig_psf_dec_forward = FieldPSFDecoder.forward

    def _counting_psf_dec_forward(self, *f_args, **f_kwargs):  # type: ignore[no-untyped-def]
        psf_dec_calls[0] += 1
        return orig_psf_dec_forward(self, *f_args, **f_kwargs)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(InterleavedExposureEncoder, "forward", _counting_enc_forward)
        mp_ctx.setattr(FieldPSFDecoder, "forward", _counting_psf_dec_forward)

        enc_calls[0] = 0
        assert cli_main(_pre_cli(tmp_path / "pre_notb.pt")) == 0
        pre_enc_notb = enc_calls[0]

        enc_calls[0] = 0
        pre_tb_dir = tmp_path / "tb_pre_full"
        assert cli_main(_pre_cli(tmp_path / "pre_withtb.pt", pre_tb_dir)) == 0
        pre_enc_withtb = enc_calls[0]
        assert pre_enc_withtb == pre_enc_notb

        enc_calls[0] = 0
        psf_dec_calls[0] = 0
        assert cli_main(_sup_cli(tmp_path / "sup_notb.pt")) == 0
        sup_enc_notb, sup_psf_notb = enc_calls[0], psf_dec_calls[0]

        enc_calls[0] = 0
        psf_dec_calls[0] = 0
        sup_tb_dir = tmp_path / "tb_sup_full"
        assert cli_main(_sup_cli(tmp_path / "sup_withtb.pt", sup_tb_dir)) == 0
        sup_enc_withtb, sup_psf_withtb = enc_calls[0], psf_dec_calls[0]
        assert sup_enc_withtb == sup_enc_notb
        assert sup_psf_withtb == sup_psf_notb

    # Verify saved checkpoint schema keys are completely unchanged when --tb-logdir is enabled
    assert set(torch.load(tmp_path / "pre_withtb.pt", map_location="cpu", weights_only=True).keys()) == set(
        torch.load(tmp_path / "pre_notb.pt", map_location="cpu", weights_only=True).keys()
    )
    assert set(torch.load(tmp_path / "sup_withtb.pt", map_location="cpu", weights_only=True).keys()) == set(
        torch.load(tmp_path / "sup_notb.pt", map_location="cpu", weights_only=True).keys()
    )

    # ------------------------------------------------------------------
    # 2. Verify EventAccumulator tags & step parity on psfr pretrain and psfr train
    # ------------------------------------------------------------------
    ea_pre = _reload_ea(pre_tb_dir)
    _assert_zero_histograms_or_param_grad_tags(ea_pre)
    pre_scalars = set(ea_pre.Tags()["scalars"])
    for req_tag in (
        "train/loss_total",
        "train/loss_spots",
        "train/loss_dm",
        "train/loss_probe",
        "optim/lr",
        "optim/muon_grad_norm",
        "optim/adamw_grad_norm",
        "model/layerscale_rms",
        "val/loss_mean",
        "val/loss_spots",
        "val/loss_dm",
        "val/loss_probe",
        "probe/spots_mse",
        "probe/dm_dropout_mse",
        "probe/tube_frames",
    ):
        assert req_tag in pre_scalars, f"Missing pretrain scalar tag {req_tag!r}"
    assert PRETRAIN_PROBE_FIGURE_TAG in ea_pre.Tags()["images"]
    assert [e.step for e in ea_pre.Scalars("train/loss_total")] == [0, 1, 2, 3]
    assert [e.step for e in ea_pre.Scalars("val/loss_mean")] == [1, 3]
    assert [e.step for e in ea_pre.Scalars("model/layerscale_rms")] == [0, 3]

    ea_sup = _reload_ea(sup_tb_dir)
    _assert_zero_histograms_or_param_grad_tags(ea_sup)
    sup_scalars = set(ea_sup.Tags()["scalars"])
    for req_tag in (
        "train/loss_total",
        "train/loss_phase",
        "train/loss_shape",
        "train/loss_flux",
        "train/loss_consistency",
        "optim/lr",
        "optim/muon_grad_norm",
        "optim/adamw_grad_norm",
        "model/layerscale_rms",
        "val/loss_ref_total",
        "val/loss_phase",
        "val/loss_hellinger",
        "val/loss_flux",
        "probe/phase_rms_rad",
        "probe/signed_piston_rad",
        "probe/hellinger_j",
        "probe/hellinger_k",
        "probe/flux_abs_error_j",
        "probe/flux_abs_error_k",
        "probe/radial_dex_core_j",
        "probe/radial_dex_ao_control_j",
        "probe/radial_dex_super_nyquist_wings_j",
        "probe/mtf_rel_error_passband_j",
    ):
        assert req_tag in sup_scalars, f"Missing supervised scalar tag {req_tag!r}"
    assert SUPERVISED_PROBE_FIGURE_TAG in ea_sup.Tags()["images"]
    assert [e.step for e in ea_sup.Scalars("train/loss_total")] == [0, 1, 2, 3]
    assert [e.step for e in ea_sup.Scalars("val/loss_ref_total")] == [1, 3]
    assert [e.step for e in ea_sup.Scalars("model/layerscale_rms")] == [0, 3]

    # ------------------------------------------------------------------
    # 3. --branch-from <stem>.stable.pt logs >= start_global_step without mutating parent --tb-logdir
    # ------------------------------------------------------------------
    parent_snapshot_before = _dir_sha256_snapshot(sup_tb_dir)
    stable_src = companion_checkpoint_path(tmp_path / "sup_withtb.pt", "stable")
    assert stable_src.is_file()
    branch_ckpt = tmp_path / "sup_branched_cons.pt"
    branch_tb_dir = tmp_path / "tb_sup_branch"
    assert (
        cli_main(
            _sup_cli(branch_ckpt, branch_tb_dir, consistency_weight=0.1)
            + ["--branch-from", str(stable_src)]
        )
        == 0
    )
    assert _dir_sha256_snapshot(sup_tb_dir) == parent_snapshot_before
    ea_branch = _reload_ea(branch_tb_dir)
    _assert_zero_histograms_or_param_grad_tags(ea_branch)
    assert [e.step for e in ea_branch.Scalars("train/loss_total")] == [2, 3]
    assert all(e.step >= 2 for tag in ea_branch.Tags()["scalars"] for e in ea_branch.Scalars(tag))
    assert all(e.value > 0.0 for e in ea_branch.Scalars("train/loss_consistency"))
    assert SUPERVISED_PROBE_FIGURE_TAG in ea_branch.Tags()["images"]

    # ------------------------------------------------------------------
    # 4. SIGUSR1 + --resume purge_step continuity on BOTH pretrain and train (matching .history.jsonl!)
    # ------------------------------------------------------------------
    orig_clip = psfr_runners.clip_psfr_grad_norms
    for kind, builder in (("pre", _pre_cli), ("sup", _sup_cli)):
        res_ckpt = tmp_path / f"{kind}_sigusr1_res.pt"
        res_tb = tmp_path / f"tb_{kind}_sigusr1_res"
        call_counter = [0]

        def _preempt_step0(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
            call_counter[0] += 1
            if call_counter[0] == 1:
                os.kill(os.getpid(), signal.SIGUSR1)
            return orig_clip(*c_args, **c_kwargs)

        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(psfr_runners, "clip_psfr_grad_norms", _preempt_step0)
            assert cli_main(builder(res_ckpt, res_tb)) == 0

        mid_saved = torch.load(res_ckpt, map_location="cpu", weights_only=True)
        assert mid_saved["global_step"] == 1

        # Simulate stale uncommitted crash events at steps 1 and 2 written after checkpoint save at step 1
        stale_writer = SummaryWriter(log_dir=str(res_tb))
        stale_writer.add_scalar("optim/lr", 999.0, global_step=1)
        stale_writer.add_scalar("optim/lr", 999.0, global_step=2)
        stale_writer.flush()
        stale_writer.close()

        assert cli_main(builder(res_ckpt, res_tb) + ["--resume"]) == 0
        hist_rows = [
            json.loads(line)
            for line in companion_history_path(res_ckpt).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ea_res = _reload_ea(res_tb)
        lr_events = ea_res.Scalars("optim/lr")
        assert [e.step for e in lr_events] == [r["global_step"] for r in hist_rows] == [0, 1, 2, 3]
        for ev, rec in zip(lr_events, hist_rows, strict=True):
            assert ev.value == pytest.approx(float(rec["lr"]), rel=1e-6, abs=1e-9)

    # ------------------------------------------------------------------
    # 5. --no-probes scalar-only mode + try...finally flush()/close() on exception
    # ------------------------------------------------------------------
    nopr_pre_tb = tmp_path / "tb_pre_noprobes"
    assert cli_main(_pre_cli(tmp_path / "pre_noprobes.pt", nopr_pre_tb, no_probes=True)) == 0
    ea_nopr_pre = _reload_ea(nopr_pre_tb)
    assert ea_nopr_pre.Tags()["images"] == []
    assert not any(t.startswith("probe/") for t in ea_nopr_pre.Tags()["scalars"])
    assert "train/loss_total" in ea_nopr_pre.Tags()["scalars"]

    nopr_sup_tb = tmp_path / "tb_sup_noprobes"
    assert cli_main(_sup_cli(tmp_path / "sup_noprobes.pt", nopr_sup_tb, no_probes=True)) == 0
    ea_nopr_sup = _reload_ea(nopr_sup_tb)
    assert ea_nopr_sup.Tags()["images"] == []
    assert not any(t.startswith("probe/") for t in ea_nopr_sup.Tags()["scalars"])
    assert "train/loss_total" in ea_nopr_sup.Tags()["scalars"]

    lifecycle_events: list[str] = []
    real_create_writer = psfr_runners.create_psfr_summary_writer

    def _LifecycleWriter(*w_args, **w_kwargs):  # type: ignore[no-untyped-def]
        inner = real_create_writer(*w_args, **w_kwargs)
        assert inner is not None
        orig_flush = inner.flush
        orig_close = inner.close

        def _wrapped_flush() -> None:
            lifecycle_events.append("flush")
            orig_flush()

        def _wrapped_close() -> None:
            lifecycle_events.append("close")
            orig_close()

        inner.flush = _wrapped_flush
        inner.close = _wrapped_close
        return inner

    def _boom_clip(*_a, **_k):  # type: ignore[no-untyped-def]
        raise RuntimeError("simulated optimizer clip error")

    for kind, runner_fn, builder in (
        ("pre", psfr_runners.run_psfr_pretrain, _pre_cli),
        ("sup", psfr_runners.run_psfr_train, _sup_cli),
    ):
        lifecycle_events.clear()
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(psfr_runners, "create_psfr_summary_writer", _LifecycleWriter)
            mp_ctx.setattr(psfr_runners, "clip_psfr_grad_norms", _boom_clip)
            with pytest.raises(RuntimeError, match="simulated optimizer clip error"):
                runner_fn(
                    parse_args(
                        builder(
                            tmp_path / f"{kind}_err.pt",
                            tmp_path / f"tb_{kind}_err",
                            no_probes=True,
                        )
                    )
                )
        assert "flush" in lifecycle_events
        assert lifecycle_events[-1] == "close"


@pytest.mark.ddp
def test_ddp_psfr_pretrain_and_train_rank0_only_tensorboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch.multiprocessing as mp
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import parse_args
    import ultimate_project.training.psfr_runners as psfr_runners

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for DDP TensorBoard tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    exp_dir = tmp_path / "ddp_tb_exps"
    for idx in range(2):
        _write_mini_supervised_specula_exposure(
            exp_dir / f"exp_{idx}",
            pupil,
            seed=8400 + idx,
            run_id=f"ddp_tb_run_{idx}",
            with_probe=False,
        )
    pre_csv = exp_dir / "pre.csv"
    pre_csv.write_text("exposure_dir,max_wind_mps\nexp_0,11.0\nexp_1,12.0\n", encoding="utf-8")
    sup_csv = exp_dir / "sup.csv"
    sup_csv.write_text("exposure_dir\nexp_0\nexp_1\n", encoding="utf-8")

    # 1. Always-on non-zero rank check (runs even inside network-isolated sandboxes):
    #    rank=1 must create ZERO directories and ZERO event files for both pretrain and train!
    rank1_pre_tb = tmp_path / "inproc_rank1_pre_tb"
    rank1_sup_tb = tmp_path / "inproc_rank1_sup_tb"
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            psfr_runners,
            "setup_distributed",
            lambda _dev="auto": (False, 1, 1, 1, torch.device("cpu")),
        )
        psfr_runners.run_psfr_pretrain(
            parse_args(
                [
                    "psfr",
                    "pretrain",
                    str(pre_csv),
                    "--no-probes",
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--max-targets",
                    "4",
                    "--grad-accum",
                    "1",
                    "--max-steps",
                    "1",
                    "--device",
                    "cpu",
                    "--checkpoint",
                    str(tmp_path / "rank1_pre.pt"),
                    "--tb-logdir",
                    str(rank1_pre_tb),
                ]
            )
        )
        psfr_runners.run_psfr_train(
            parse_args(
                [
                    "psfr",
                    "train",
                    str(sup_csv),
                    "--no-probes",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--grad-accum",
                    "1",
                    "--max-steps",
                    "1",
                    "--device",
                    "cpu",
                    "--checkpoint",
                    str(tmp_path / "rank1_sup.pt"),
                    "--tb-logdir",
                    str(rank1_sup_tb),
                ]
            )
        )
    assert not rank1_pre_tb.exists()
    assert not rank1_sup_tb.exists()

    # 2. Live 2-rank gloo DDP execution across rank 0 and rank 1
    port_pre = _require_loopback_tcp_port()
    pre_ns = parse_args(
        [
            "psfr",
            "pretrain",
            str(pre_csv),
            "--no-probes",
            "--subaperture-pitch-m",
            "0.24757",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--max-targets",
            "4",
            "--grad-accum",
            "1",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--checkpoint",
            str(tmp_path / "ddp2_pre.pt"),
            "--tb-logdir",
            str(tmp_path / "ddp2_pre_tb_placeholder"),
        ]
    )
    pre_rank_root = tmp_path / "ddp2_pre_ranks"
    mp.spawn(
        _ddp_tb_runner_worker,
        args=(2, port_pre, "pretrain", vars(pre_ns), pre_rank_root),
        nprocs=2,
        join=True,
    )
    assert (pre_rank_root / "rank_0").is_dir()
    assert len(list((pre_rank_root / "rank_0").glob("events.out.tfevents.*"))) == 1
    assert not (pre_rank_root / "rank_1").exists()
    ea_ddp_pre = EventAccumulator(str(pre_rank_root / "rank_0"))
    ea_ddp_pre.Reload()
    assert "train/loss_total" in ea_ddp_pre.Tags()["scalars"]

    port_sup = _require_loopback_tcp_port()
    sup_ns = parse_args(
        [
            "psfr",
            "train",
            str(sup_csv),
            "--no-probes",
            "--dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--phase-depth",
            "1",
            "--psf-depth",
            "1",
            "--grad-accum",
            "1",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--checkpoint",
            str(tmp_path / "ddp2_sup.pt"),
            "--tb-logdir",
            str(tmp_path / "ddp2_sup_tb_placeholder"),
        ]
    )
    sup_rank_root = tmp_path / "ddp2_sup_ranks"
    mp.spawn(
        _ddp_tb_runner_worker,
        args=(2, port_sup, "train", vars(sup_ns), sup_rank_root),
        nprocs=2,
        join=True,
    )
    assert (sup_rank_root / "rank_0").is_dir()
    assert len(list((sup_rank_root / "rank_0").glob("events.out.tfevents.*"))) == 1
    assert not (sup_rank_root / "rank_1").exists()
    ea_ddp_sup = EventAccumulator(str(sup_rank_root / "rank_0"))
    ea_ddp_sup.Reload()
    assert "train/loss_total" in ea_ddp_sup.Tags()["scalars"]


def test_psfr_lr_range_and_sobol_sweep_tensorboard_hparams_divergence_and_aggregate_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import main as cli_main, parse_args
    import ultimate_project.training.psfr_sweep as psfr_sweep

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop sweep TensorBoard tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    exp_dir = tmp_path / "sweep_tb_exps"
    for idx in range(3):
        _write_mini_supervised_specula_exposure(
            exp_dir / f"tr_{idx}",
            pupil,
            seed=9100 + idx,
            run_id=f"sw_tb_tr_{idx}",
            with_probe=False,
        )
    _write_mini_supervised_specula_exposure(
        exp_dir / "val_0",
        pupil,
        seed=9200,
        run_id="sw_tb_val_0",
        with_probe=False,
    )
    pre_train_csv = exp_dir / "pre_tr.csv"
    pre_train_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"tr_{i},12.0" for i in range(3)]) + "\n",
        encoding="utf-8",
    )
    pre_val_csv = exp_dir / "pre_val.csv"
    pre_val_csv.write_text("exposure_dir,max_wind_mps\nval_0,11.0\n", encoding="utf-8")
    sup_train_csv = exp_dir / "sup_tr.csv"
    sup_train_csv.write_text(
        "\n".join(["exposure_dir"] + [f"tr_{i}" for i in range(3)]) + "\n",
        encoding="utf-8",
    )
    sup_val_csv = exp_dir / "sup_val.csv"
    sup_val_csv.write_text("exposure_dir\nval_0\n", encoding="utf-8")

    def _reload_ea(logdir: Path) -> EventAccumulator:
        ea = EventAccumulator(str(logdir), size_guidance={"scalars": 0, "tensors": 0})
        ea.Reload()
        return ea

    def _dir_fingerprint(root: Path) -> dict[str, tuple[int, str]]:
        return {
            p.relative_to(root).as_posix(): (
                p.stat().st_mtime_ns,
                hashlib.sha256(p.read_bytes()).hexdigest(),
            )
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    # 1. Fail-fast ImportError on direct runner invocation when tensorboard is blocked
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setitem(sys.modules, "tensorboard", None)
        mp_ctx.setitem(sys.modules, "torch.utils.tensorboard", None)
        with pytest.raises(ImportError, match="tensorboard"):
            psfr_sweep.run_psfr_lr_range(
                parse_args(
                    [
                        "psfr",
                        "lr-range",
                        str(sup_train_csv),
                        "--outdir",
                        str(tmp_path / "blocked_lrr_out"),
                        "--tb-logdir",
                        str(tmp_path / "blocked_lrr_tb"),
                    ]
                )
            )
        with pytest.raises(ImportError, match="tensorboard"):
            psfr_sweep.run_psfr_sobol_sweep(
                parse_args(
                    [
                        "psfr",
                        "sobol-sweep",
                        str(sup_train_csv),
                        "--val-manifest",
                        str(sup_val_csv),
                        "--outdir",
                        str(tmp_path / "blocked_sob_out"),
                        "--tb-logdir",
                        str(tmp_path / "blocked_sob_tb"),
                    ]
                )
            )

    # 2. psfr lr-range healthy (supervised + pretrain) AND immediate step-0 early divergence!
    lrr_sup_out = tmp_path / "lrr_sup_out"
    lrr_sup_tb = tmp_path / "lrr_sup_tb"
    assert (
        cli_main(
            [
                "psfr",
                "lr-range",
                str(sup_train_csv),
                "--val-manifest",
                str(sup_val_csv),
                "--objective",
                "supervised",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--val-queries",
                "4",
                "--grad-accum",
                "1",
                "--lr-min",
                "1e-5",
                "--lr-max",
                "5e-4",
                "--lr-test-steps",
                "3",
                "--val-every",
                "2",
                "--device",
                "cpu",
                "--outdir",
                str(lrr_sup_out),
                "--tb-logdir",
                str(lrr_sup_tb),
            ]
        )
        == 0
    )
    ea_lrr = _reload_ea(lrr_sup_tb)
    assert ea_lrr.Tags()["histograms"] == []
    lrr_scalars = set(ea_lrr.Tags()["scalars"])
    for req_tag in (
        "lr_range/lr",
        "lr_range/raw_train_loss",
        "lr_range/smooth_train_loss",
        "lr_range/loss_phase",
        "lr_range/loss_shape",
        "lr_range/loss_flux",
        "lr_range/muon_grad_norm",
        "lr_range/adamw_grad_norm",
        "lr_range/val_loss",
        "lr_range/suggested_lr_low",
        "lr_range/suggested_lr_high",
        "lr_range/anchor_lr",
        "lr_range/diverged",
    ):
        assert req_tag in lrr_scalars, f"Missing lr-range scalar tag {req_tag!r}"
        assert all(math.isfinite(e.value) for e in ea_lrr.Scalars(req_tag))
    assert [e.step for e in ea_lrr.Scalars("lr_range/raw_train_loss")] == [0, 1, 2]
    assert [e.step for e in ea_lrr.Scalars("lr_range/val_loss")] == [0, 2]
    assert ea_lrr.Scalars("lr_range/diverged")[-1].value == pytest.approx(0.0)
    assert "lr_range/suggestion/text_summary" in ea_lrr.Tags()["tensors"]

    # Immediate step-0 divergence in lr-range still logs finite suggested [lr_low, lr_high] window!
    lrr_div_out = tmp_path / "lrr_div_out"
    lrr_div_tb = tmp_path / "lrr_div_tb"
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            psfr_sweep,
            "_run_accumulated_step",
            lambda *_a, **_k: {
                "diverged": True,
                "train_loss": math.nan,
                "term_losses": {},
                "muon_grad_norm": math.inf,
                "adamw_grad_norm": math.nan,
            },
        )
        assert (
            cli_main(
                [
                    "psfr",
                    "lr-range",
                    str(pre_train_csv),
                    "--objective",
                    "pretrain",
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--max-targets",
                    "4",
                    "--grad-accum",
                    "1",
                    "--lr-min",
                    "2e-5",
                    "--lr-max",
                    "2e-3",
                    "--lr-test-steps",
                    "4",
                    "--device",
                    "cpu",
                    "--outdir",
                    str(lrr_div_out),
                    "--tb-logdir",
                    str(lrr_div_tb),
                ]
            )
            == 0
        )
    ea_lrr_div = _reload_ea(lrr_div_tb)
    for req_tag in (
        "lr_range/lr",
        "lr_range/suggested_lr_low",
        "lr_range/suggested_lr_high",
        "lr_range/anchor_lr",
        "lr_range/diverged",
    ):
        assert req_tag in ea_lrr_div.Tags()["scalars"]
        assert all(math.isfinite(e.value) for e in ea_lrr_div.Scalars(req_tag))
    assert ea_lrr_div.Scalars("lr_range/diverged")[-1].value == pytest.approx(1.0)
    assert ea_lrr_div.Scalars("lr_range/suggested_lr_low")[-1].value == pytest.approx(5e-6)
    assert ea_lrr_div.Scalars("lr_range/suggested_lr_high")[-1].value == pytest.approx(2e-5)

    # 3. psfr sobol-sweep Slurm-array (--trial-index) isolation, run_name=".", and --aggregate-only non-mutation!
    sobol_arr_out = tmp_path / "sobol_arr_out"
    sobol_arr_tb = tmp_path / "sobol_arr_tb"
    base_sobol_cli = [
        "psfr",
        "sobol-sweep",
        str(sup_train_csv),
        "--val-manifest",
        str(sup_val_csv),
        "--objective",
        "supervised",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--val-queries",
        "4",
        "--grad-accum",
        "1",
        "--qr-draws",
        "3",
        "--sweep-steps",
        "2",
        "--qr-lr-min",
        "2e-5",
        "--qr-lr-max",
        "2e-4",
        "--device",
        "cpu",
        "--outdir",
        str(sobol_arr_out),
        "--tb-logdir",
        str(sobol_arr_tb),
    ]
    for idx in (2, 0, 1):
        assert cli_main(base_sobol_cli + ["--trial-index", str(idx)]) == 0

    # Strictly disjoint <tb_logdir>/trial_{idx:04d}/ directories, zero top-level event files, zero nested subdirs!
    assert [p.name for p in sorted(sobol_arr_tb.iterdir())] == ["trial_0000", "trial_0001", "trial_0002"]
    for idx in range(3):
        t_dir = sobol_arr_tb / f"trial_{idx:04d}"
        assert t_dir.is_dir()
        assert [p.name for p in t_dir.iterdir() if p.is_dir()] == []
        ea_t = _reload_ea(t_dir)
        assert ea_t.Tags()["histograms"] == []
        t_scalars = set(ea_t.Tags()["scalars"])
        for req_tag in (
            "sweep/lr",
            "sweep/train_loss",
            "sweep/smooth_train_loss",
            "sweep/muon_grad_norm",
            "sweep/adamw_grad_norm",
            "sweep/val_loss",
            "hparam/best_val_loss",
            "hparam/final_train_loss",
            "hparam/diverged",
        ):
            assert req_tag in t_scalars, f"Missing Sobol trial_{idx:04d} scalar tag {req_tag!r}"
            assert all(math.isfinite(e.value) for e in ea_t.Scalars(req_tag))
        assert ea_t.Scalars("hparam/diverged")[-1].value == pytest.approx(0.0)
        hp_tags = set(ea_t.PluginTagToContent("hparams").keys())
        assert {"_hparams_/experiment", "_hparams_/session_start_info", "_hparams_/session_end_info"}.issubset(
            hp_tags
        )

    # --aggregate-only (with and without --tb-logdir) MUST NOT touch any trial event files!
    fp_before_agg = _dir_fingerprint(sobol_arr_tb)
    assert (
        cli_main(
            [
                "psfr",
                "sobol-sweep",
                "--aggregate-only",
                "--outdir",
                str(sobol_arr_out),
                "--tb-logdir",
                str(sobol_arr_tb),
            ]
        )
        == 0
    )
    assert _dir_fingerprint(sobol_arr_tb) == fp_before_agg

    # 4. Multi-trial Sobol sweep with diverged trials (NaN/Inf step-0 crash + NaN validation) + non-zero rank silence!
    sobol_div_out = tmp_path / "sobol_div_out"
    sobol_div_tb = tmp_path / "sobol_div_tb"
    real_acc_step = psfr_sweep._run_accumulated_step
    real_eval_val = psfr_sweep._evaluate_sweep_validation
    trial_step_calls = [0]
    val_calls = [0]

    def _mixed_divergence_step(*s_args, **s_kwargs):  # type: ignore[no-untyped-def]
        trial_step_calls[0] += 1
        # Trial 0 step 0 (call 1) diverges immediately with NaN/Inf!
        if trial_step_calls[0] == 1:
            return {
                "diverged": True,
                "train_loss": math.nan,
                "term_losses": {},
                "muon_grad_norm": math.inf,
                "adamw_grad_norm": math.nan,
            }
        return real_acc_step(*s_args, **s_kwargs)

    def _mixed_divergence_val(*v_args, **v_kwargs):  # type: ignore[no-untyped-def]
        val_calls[0] += 1
        # First validation call (Trial 1 final step) returns NaN! Trial 2 succeeds!
        if val_calls[0] == 1:
            return math.nan
        return real_eval_val(*v_args, **v_kwargs)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(psfr_sweep, "_run_accumulated_step", _mixed_divergence_step)
        mp_ctx.setattr(psfr_sweep, "_evaluate_sweep_validation", _mixed_divergence_val)
        assert (
            cli_main(
                [
                    "psfr",
                    "sobol-sweep",
                    str(pre_train_csv),
                    "--val-manifest",
                    str(pre_val_csv),
                    "--objective",
                    "pretrain",
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--max-targets",
                    "4",
                    "--grad-accum",
                    "1",
                    "--qr-draws",
                    "3",
                    "--sweep-steps",
                    "2",
                    "--qr-lr-min",
                    "2e-5",
                    "--qr-lr-max",
                    "2e-4",
                    "--device",
                    "cpu",
                    "--outdir",
                    str(sobol_div_out),
                    "--tb-logdir",
                    str(sobol_div_tb),
                ]
            )
            == 0
        )

    for idx, expected_div in ((0, 1.0), (1, 1.0), (2, 0.0)):
        t_dir = sobol_div_tb / f"trial_{idx:04d}"
        assert t_dir.is_dir()
        assert [p.name for p in t_dir.iterdir() if p.is_dir()] == []
        ea_d = _reload_ea(t_dir)
        hp_tags = set(ea_d.PluginTagToContent("hparams").keys())
        assert {"_hparams_/experiment", "_hparams_/session_start_info", "_hparams_/session_end_info"}.issubset(
            hp_tags
        )
        for tag_name in ea_d.Tags()["scalars"]:
            assert all(math.isfinite(e.value) for e in ea_d.Scalars(tag_name))
        assert ea_d.Scalars("hparam/diverged")[-1].value == pytest.approx(expected_div)
        best_v = ea_d.Scalars("hparam/best_val_loss")[-1].value
        final_tr = ea_d.Scalars("hparam/final_train_loss")[-1].value
        assert math.isfinite(best_v) and math.isfinite(final_tr)
        if expected_div == 1.0:
            assert best_v == pytest.approx(psfr_sweep.SOBOL_DIVERGED_METRIC_SENTINEL)
        else:
            assert best_v < psfr_sweep.SOBOL_DIVERGED_METRIC_SENTINEL

    # 4b. Mid-trial divergence under --val-every 1 (step 0 healthy with finite val_loss < 1e5 -> step 1 diverges)
    #     must record hparam/best_val_loss == SOBOL_DIVERGED_METRIC_SENTINEL (1e5), never step 0's pre-explosion val_loss!
    mid_div_out = tmp_path / "sobol_mid_val_div_out"
    mid_div_tb = tmp_path / "sobol_mid_val_div_tb"
    mid_step_calls = [0]

    def _step0_healthy_step1_diverged(*s_args, **s_kwargs):  # type: ignore[no-untyped-def]
        mid_step_calls[0] += 1
        if mid_step_calls[0] == 2:
            return {
                "diverged": True,
                "train_loss": math.nan,
                "term_losses": {},
                "muon_grad_norm": math.inf,
                "adamw_grad_norm": math.nan,
            }
        return real_acc_step(*s_args, **s_kwargs)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(psfr_sweep, "_run_accumulated_step", _step0_healthy_step1_diverged)
        assert (
            cli_main(
                [
                    "psfr",
                    "sobol-sweep",
                    str(pre_train_csv),
                    "--val-manifest",
                    str(pre_val_csv),
                    "--objective",
                    "pretrain",
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--max-targets",
                    "4",
                    "--grad-accum",
                    "1",
                    "--qr-draws",
                    "1",
                    "--trial-index",
                    "0",
                    "--sweep-steps",
                    "2",
                    "--val-every",
                    "1",
                    "--qr-lr-min",
                    "2e-5",
                    "--qr-lr-max",
                    "2e-4",
                    "--device",
                    "cpu",
                    "--outdir",
                    str(mid_div_out),
                    "--tb-logdir",
                    str(mid_div_tb),
                ]
            )
            == 0
        )

    ea_mid_div = _reload_ea(mid_div_tb / "trial_0000")
    step0_vals = ea_mid_div.Scalars("sweep/val_loss")
    assert len(step0_vals) == 1 and step0_vals[0].step == 0 and step0_vals[0].value < 1e3
    assert ea_mid_div.Scalars("hparam/diverged")[-1].value == pytest.approx(1.0)
    assert ea_mid_div.Scalars("hparam/best_val_loss")[-1].value == pytest.approx(
        psfr_sweep.SOBOL_DIVERGED_METRIC_SENTINEL
    )

    # Non-zero DDP rank silence on both run_psfr_lr_range and run_psfr_sobol_sweep
    rank1_lrr_tb = tmp_path / "rank1_lrr_tb"
    rank1_sob_tb = tmp_path / "rank1_sob_tb"
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            psfr_sweep,
            "setup_distributed",
            lambda _dev="auto": (False, 1, 1, 1, torch.device("cpu")),
        )
        psfr_sweep.run_psfr_lr_range(
            parse_args(
                [
                    "psfr",
                    "lr-range",
                    str(pre_train_csv),
                    "--objective",
                    "pretrain",
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--max-targets",
                    "4",
                    "--grad-accum",
                    "1",
                    "--lr-test-steps",
                    "1",
                    "--device",
                    "cpu",
                    "--outdir",
                    str(tmp_path / "rank1_lrr_out"),
                    "--tb-logdir",
                    str(rank1_lrr_tb),
                ]
            )
        )
        psfr_sweep.run_psfr_sobol_sweep(
            parse_args(
                [
                    "psfr",
                    "sobol-sweep",
                    str(pre_train_csv),
                    "--val-manifest",
                    str(pre_val_csv),
                    "--objective",
                    "pretrain",
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--max-targets",
                    "4",
                    "--grad-accum",
                    "1",
                    "--qr-draws",
                    "2",
                    "--trial-index",
                    "0",
                    "--sweep-steps",
                    "1",
                    "--qr-lr-min",
                    "2e-5",
                    "--qr-lr-max",
                    "2e-4",
                    "--device",
                    "cpu",
                    "--outdir",
                    str(tmp_path / "rank1_sob_out"),
                    "--tb-logdir",
                    str(rank1_sob_tb),
                ]
            )
        )
    assert not rank1_lrr_tb.exists()
    assert not rank1_sob_tb.exists()


def test_configurable_num_registers_16_rope_grid_gradients_and_subaru_pupil() -> None:
    from ultimate_project.models.densevit import make_center_coords_2d
    from ultimate_project.models.psfr import illuminated_subapertures
    from ultimate_project.optics.pupil import generate_subaru_pupil

    # 1. Config default and positive-integer validation.
    assert ExposureConfig().num_registers == 4
    for bad_num_reg in (0, -1, -16, True, False, 4.0):
        with pytest.raises(ValueError):
            _mini_config(num_registers=bad_num_reg)  # type: ignore[arg-type]

    # 2. num_registers=16 places registers on an exact 4 x 4 virtual 10^3-base 2D-RoPE grid
    #    and backpropagates finite non-zero gradients to register_tokens under omega attention.
    torch.manual_seed(41)
    pupil_32 = generate_subaru_pupil(32, dtype=torch.float32)
    assert int(illuminated_subapertures(pupil_32, 4).numel()) == 16
    pupil_256 = generate_subaru_pupil(256, dtype=torch.float32)
    assert int(illuminated_subapertures(pupil_256, 32).numel()) == 788

    cfg_16 = _mini_config(
        dim=16,
        heads=2,
        encoder_pairs=3,
        encoder_attention="omega",
        num_registers=16,
        phase_depth=1,
        psf_depth=1,
        stamp=8,
        fft_size=64,
    )
    model = PSFReconstructionTransformer(pupil_32, cfg_16).train()
    assert model.encoder.spatial.num_registers == 16
    assert model.encoder.spatial.register_tokens.shape == (1, 16, 16)

    frame_attn = model.encoder.frame_blocks[0].attn
    reg_coords = frame_attn._register_coords(16, device=pupil_32.device, dtype=torch.float32)
    expected_grid = make_center_coords_2d(4, 4, device=pupil_32.device, dtype=torch.float32)
    assert reg_coords.shape == (16, 2)
    torch.testing.assert_close(reg_coords, expected_grid, rtol=0.0, atol=0.0)
    assert frame_attn.reg_rope_x.base == pytest.approx(1e-3)
    assert frame_attn.reg_rope_y.base == pytest.approx(1e-3)

    frames = torch.rand(1, 3, 28, 28)
    commands = torch.randn(1, 3, cfg_16.modes)
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [3.0, -2.0, 2200.0]]])
    out = model(frames, commands, queries)
    loss = out["phase_j_rad"].square().mean() + out["psf"].square().mean()
    loss.backward()

    reg_grad = model.encoder.spatial.register_tokens.grad
    assert reg_grad is not None
    assert reg_grad.isfinite().all()
    assert float(reg_grad.abs().sum().item()) > 0.0


def test_psfr_pretrain_sobol_summary_resolution_override_and_resume(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from ultimate_project.cli import parse_args
    from ultimate_project.training import resolve_pretrain_sobol_hyperparams, run_psfr_pretrain

    # 1. Unit tests on resolve_pretrain_sobol_hyperparams (diverged skip, unsorted val_loss, tie-break by trial, errors).
    sobol_csv = tmp_path / "psfr_sobol_summary.csv"
    sobol_csv.write_text(
        "\n".join(
            [
                "trial,objective,lr,beta1,muon_momentum,weight_decay,steps_completed,diverged,train_loss_ema,val_loss",
                "0,pretrain,9.0e-4,0.86,0.95,0.01,10,True,0.001,0.001",
                "1,pretrain,1.2e-4,0.89,0.95,0.02,10,False,0.50,0.42",
                "5,pretrain,2.7e-4,0.91,0.95,0.03,10,False,0.20,0.18",
                "2,pretrain,2.3e-4,0.92,0.95,0.015,10,False,0.21,0.18",
                "3,pretrain,3.0e-4,0.93,0.95,0.04,10,False,0.10,nan",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    top1 = resolve_pretrain_sobol_hyperparams(sobol_csv)
    assert top1["trial"] == 2
    assert top1["lr"] == pytest.approx(2.3e-4)
    assert top1["beta1"] == pytest.approx(0.92)
    assert top1["weight_decay"] == pytest.approx(0.015)
    assert top1["val_loss"] == pytest.approx(0.18)

    all_div_csv = tmp_path / "all_diverged.csv"
    all_div_csv.write_text(
        "\n".join(
            [
                "trial,objective,lr,beta1,muon_momentum,weight_decay,steps_completed,diverged,train_loss_ema,val_loss",
                "0,pretrain,1e-3,0.9,0.95,0.05,5,True,nan,0.1",
                "1,pretrain,2e-3,0.9,0.95,0.05,5,False,nan,inf",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no non-diverged trials"):
        resolve_pretrain_sobol_hyperparams(all_div_csv)

    bad_cols_csv = tmp_path / "bad_cols.csv"
    bad_cols_csv.write_text("trial,lr\n0,1e-4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        resolve_pretrain_sobol_hyperparams(bad_cols_csv)

    with pytest.raises(ValueError, match="does not exist"):
        resolve_pretrain_sobol_hyperparams(tmp_path / "missing_sobol.csv")

    # 2. End-to-end psfr pretrain with --sobol-summary, explicit --lr override, --resume, and all-diverged failure.
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for pretrain Sobol hand-off test")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_specula_exposure(tmp_path / f"s_exp_{i}", pupil, seed=800 + i, run_id=f"sobol_pre_{i}")
    train_csv = tmp_path / "train.csv"
    train_csv.write_text("exposure_dir,max_wind_mps\ns_exp_0,10.0\ns_exp_1,12.0\n", encoding="utf-8")

    # Reject bool val_every_steps in direct runner call.
    with pytest.raises(ValueError, match="val-every-steps"):
        run_psfr_pretrain(
            SimpleNamespace(
                manifest=train_csv,
                checkpoint=tmp_path / "bad_bool.pt",
                epochs=1,
                max_targets=4,
                command_delay_steps=1,
                mask_fraction=0.75,
                source_dropout=0.15,
                val_every_steps=True,
                telemetry_source=[],
                subaperture_pitch_m=0.24757,
                cadence_s=0.002,
                max_wind_mps=None,
                encoder_attention="interleaved",
                device="cpu",
                seed=19,
                resume=False,
            )
        )

    ckpt_sobol = tmp_path / "sobol_pre.pt"
    base_cli = [
        "psfr",
        "pretrain",
        str(train_csv),
        "--checkpoint",
        str(ckpt_sobol),
        "--no-probes",
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--grad-accum",
        "1",
        "--device",
        "cpu",
    ]
    run_psfr_pretrain(parse_args(base_cli + ["--sobol-summary", str(sobol_csv), "--epochs", "1"]))
    saved = torch.load(ckpt_sobol, map_location="cpu", weights_only=True)
    assert saved["schedule"]["lr"] == pytest.approx(2.3e-4)
    assert saved["schedule"]["beta1"] == pytest.approx(0.92)
    assert saved["schedule"]["weight_decay"] == pytest.approx(0.015)

    # Seamless --resume with the same --sobol-summary extending from epoch 1 -> 2.
    resumed = run_psfr_pretrain(
        parse_args(base_cli + ["--sobol-summary", str(sobol_csv), "--epochs", "2", "--resume"])
    )
    assert resumed["epoch"] == 2

    # Explicit --lr override wins while beta1 and weight_decay still come from --sobol-summary.
    ckpt_override = tmp_path / "sobol_override.pt"
    ov_cli = list(base_cli)
    ov_cli[ov_cli.index("--checkpoint") + 1] = str(ckpt_override)
    run_psfr_pretrain(
        parse_args(ov_cli + ["--sobol-summary", str(sobol_csv), "--lr", "3.5e-4", "--max-steps", "1"])
    )
    saved_ov = torch.load(ckpt_override, map_location="cpu", weights_only=True)
    assert saved_ov["schedule"]["lr"] == pytest.approx(3.5e-4)
    assert saved_ov["schedule"]["beta1"] == pytest.approx(0.92)
    assert saved_ov["schedule"]["weight_decay"] == pytest.approx(0.015)

    # All-diverged CSV fails fast in run_psfr_pretrain.
    ckpt_fail = tmp_path / "sobol_fail.pt"
    fail_cli = list(base_cli)
    fail_cli[fail_cli.index("--checkpoint") + 1] = str(ckpt_fail)
    with pytest.raises(ValueError, match="no non-diverged trials"):
        run_psfr_pretrain(parse_args(fail_cli + ["--sobol-summary", str(all_div_csv), "--max-steps", "1"]))


def test_psfr_pretrain_val_every_steps_and_idempotent_completed_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.training import (
        companion_checkpoint_path,
        companion_history_path,
        companion_probes_dir,
        psfr_runners,
        run_psfr_pretrain,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for pretrain mid-epoch val and idempotent resume test")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(6):
        _write_mini_specula_exposure(tmp_path / f"tr_{i}", pupil, seed=900 + i, run_id=f"tr_run_{i}")
    for i in range(2):
        _write_mini_specula_exposure(tmp_path / f"va_{i}", pupil, seed=950 + i, run_id=f"va_run_{i}")

    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"tr_{i},11.0" for i in range(6)]) + "\n",
        encoding="utf-8",
    )
    val_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"va_{i},10.0" for i in range(2)]) + "\n",
        encoding="utf-8",
    )

    orig_eval_val = psfr_runners._evaluate_pretrain_validation
    val_calls: list[int] = []

    def _spy_eval_val(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        val_calls.append(len(val_calls) + 1)
        return orig_eval_val(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "_evaluate_pretrain_validation", _spy_eval_val)

    ckpt = tmp_path / "midval_pre.pt"
    tb_dir = tmp_path / "tb_midval"
    cli_base = [
        "psfr",
        "pretrain",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--checkpoint",
        str(ckpt),
        "--tb-logdir",
        str(tb_dir),
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--grad-accum",
        "1",
        "--save-every-steps",
        "2",
        "--val-every-steps",
        "2",
        "--max-steps",
        "4",
        "--device",
        "cpu",
    ]
    assert cli_main(cli_base) == 0
    # 1 epoch = 6 updates; --max-steps 4 with --val-every-steps 2 validates at update 2 (step 1) and update 4 (step 3) only!
    assert len(val_calls) == 2

    best_ckpt = companion_checkpoint_path(ckpt, "best")
    stable_ckpt = companion_checkpoint_path(ckpt, "stable")
    history_path = companion_history_path(ckpt)
    probes_dir = companion_probes_dir(ckpt)
    assert ckpt.is_file()
    assert best_ckpt.is_file()
    assert stable_ckpt.is_file()
    assert history_path.is_file()
    assert probes_dir.is_dir() and list(probes_dir.glob("step_*.npz"))
    assert tb_dir.is_dir() and list(tb_dir.glob("events.out.tfevents.*"))

    records = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [int(r["global_step"]) for r in records] == [0, 1, 2, 3]
    assert "val_metrics" not in records[0]
    assert "val_metrics" in records[1]
    assert "val_metrics" not in records[2]
    assert "val_metrics" in records[3]
    for idx in (1, 3):
        vm = records[idx]["val_metrics"]
        assert math.isfinite(vm["mean_val_loss"])
        assert math.isfinite(vm["spots"])
        assert math.isfinite(vm["dm"])

    ea = EventAccumulator(str(tb_dir), size_guidance={"images": 0, "scalars": 0})
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))
    for tag in ("val/loss_mean", "val/loss_spots", "val/loss_dm"):
        assert tag in scalar_tags
        assert [int(ev.step) for ev in ea.Scalars(tag)] == [1, 3]

    # Snapshot exact file lists, bytes, and mtime_ns before idempotent completed-horizon --resume.
    def _snapshot_artifacts() -> dict[str, tuple[int, bytes]]:
        snap: dict[str, tuple[int, bytes]] = {}
        for p in (ckpt, best_ckpt, stable_ckpt, history_path):
            snap[str(p)] = (p.stat().st_mtime_ns, p.read_bytes())
        for d in (probes_dir, tb_dir):
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    snap[str(f)] = (f.stat().st_mtime_ns, f.read_bytes())
        return snap

    before_snap = _snapshot_artifacts()
    capsys.readouterr()

    # Re-invoking --resume on completed 4-step checkpoint exits 0 and mutates ZERO files (even if --val-every-steps changes).
    assert cli_main(cli_base + ["--resume"]) == 0
    out_msg = capsys.readouterr().out
    assert "already completed" in out_msg
    assert len(val_calls) == 2
    assert _snapshot_artifacts() == before_snap

    # Changing --val-every-steps on completed --resume is also non-destructive and exits 0.
    alt_val_cli = [x if x != "2" else "1" for x in cli_base]
    alt_val_cli[alt_val_cli.index("--heads") + 1] = "2"
    alt_val_cli[alt_val_cli.index("--save-every-steps") + 1] = "2"
    assert cli_main(alt_val_cli + ["--resume"]) == 0
    assert _snapshot_artifacts() == before_snap

    # Shrinking --max-steps below completed global_step=4 MUST still raise ValueError.
    shrink_cli = list(cli_base)
    shrink_cli[shrink_cli.index("--max-steps") + 1] = "3"
    with pytest.raises(ValueError):
        run_psfr_pretrain(parse_args(shrink_cli + ["--resume"]))

    # Epoch-boundary dedup & idempotency: 2 train exposures, grad_accum=1, --epochs 1, --val-every-steps 2 -> 1 val call total!
    val_calls.clear()
    ep_train_csv = tmp_path / "ep_train.csv"
    ep_train_csv.write_text("exposure_dir,max_wind_mps\ntr_0,11.0\ntr_1,11.0\n", encoding="utf-8")
    ep_ckpt = tmp_path / "ep_boundary.pt"
    ep_cli = [
        "psfr",
        "pretrain",
        str(ep_train_csv),
        "--val-manifest",
        str(val_csv),
        "--checkpoint",
        str(ep_ckpt),
        "--no-probes",
        "--subaperture-pitch-m",
        "0.24757",
        "--dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--max-targets",
        "4",
        "--grad-accum",
        "1",
        "--val-every-steps",
        "2",
        "--epochs",
        "1",
        "--device",
        "cpu",
    ]
    assert cli_main(ep_cli) == 0
    assert len(val_calls) == 1
    ep_hist = companion_history_path(ep_ckpt)
    ep_before = (ep_ckpt.stat().st_mtime_ns, ep_ckpt.read_bytes(), ep_hist.stat().st_mtime_ns, ep_hist.read_bytes())
    assert cli_main(ep_cli + ["--resume"]) == 0
    assert len(val_calls) == 1
    assert (ep_ckpt.stat().st_mtime_ns, ep_ckpt.read_bytes(), ep_hist.stat().st_mtime_ns, ep_hist.read_bytes()) == ep_before


def _ddp_pretrain_eval_worker(
    rank: int,
    world_size: int,
    port: int,
    args_dict: dict[str, object],
    per_rank_tb_root: Path | None,
) -> None:
    import argparse
    import os
    import ultimate_project.training.psfr_runners as psfr_runners

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    local_args = dict(args_dict)
    if per_rank_tb_root is not None:
        local_args["tb_logdir"] = per_rank_tb_root / f"rank_{rank}"
    try:
        psfr_runners.run_psfr_pretrain_eval(argparse.Namespace(**local_args))
    finally:
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


def _build_pretrain_eval_fixture(tmp_path: Path) -> tuple[Path, Path]:
    import json
    from ultimate_project.cli import parse_args
    from ultimate_project.training import run_psfr_pretrain

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0

    for i in range(2):
        _write_mini_specula_exposure(
            tmp_path / f"ev_tr_{i}", pupil, seed=1100 + i, run_id=f"ev_tr_run_{i}", t_steps=4
        )
    train_csv = tmp_path / "train.csv"
    train_csv.write_text("exposure_dir,max_wind_mps\nev_tr_0,10.0\nev_tr_1,12.0\n", encoding="utf-8")

    val_specs = [
        ("ev_va_ref_0", 1200, "ev_va_run_ref", "reference_profile", 9.5),
        ("ev_va_ref_1", 1201, "ev_va_run_ref", "reference_profile", 10.5),
        ("ev_va_int_0", 1202, "ev_va_run_int", "intermediate_profile", 14.0),
        ("ev_va_int_1", 1203, "ev_va_run_int", "intermediate_profile", 15.0),
    ]
    for dirname, seed_i, rid, camp, _wind in val_specs:
        exp_d = tmp_path / dirname
        _write_mini_specula_exposure(exp_d, pupil, seed=seed_i, run_id=rid, t_steps=4)
        meta_path = exp_d / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["campaign"] = camp
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    val_csv = tmp_path / "val.csv"
    val_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"{d},{w}" for d, _, _, _, w in val_specs]) + "\n",
        encoding="utf-8",
    )

    ckpt = tmp_path / "eval_pre.pt"
    run_psfr_pretrain(
        parse_args(
            [
                "psfr",
                "pretrain",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--val-windows-per-obs",
                "1",
                "--checkpoint",
                str(ckpt),
                "--no-probes",
                "--subaperture-pitch-m",
                "0.24757",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--num-registers",
                "4",
                "--max-targets",
                "4",
                "--grad-accum",
                "1",
                "--max-steps",
                "1",
                "--device",
                "cpu",
            ]
        )
    )
    return ckpt, val_csv


def test_psfr_pretrain_eval_only_analytical_perturbation_campaigns_and_tensorboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.models.psfr import select_rows
    from ultimate_project.training import psfr_runners, run_psfr_pretrain_eval

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for pretrain eval-only test")

    ckpt, val_csv = _build_pretrain_eval_fixture(tmp_path)

    # 1. Standalone 1-rank --eval-only via CLI (no training manifest, no --subaperture-pitch-m!) with TensorBoard.
    out_1r = tmp_path / "eval_1r"
    tb_1r = tmp_path / "tb_1r"
    eval_cli = [
        "psfr",
        "pretrain",
        "--eval-only",
        "--checkpoint",
        str(ckpt),
        "--val-manifest",
        str(val_csv),
        "--eval-output-dir",
        str(out_1r),
        "--tb-logdir",
        str(tb_1r),
        "--device",
        "cpu",
    ]
    assert cli_main(eval_cli) == 0
    assert (out_1r / "summary.json").is_file()
    assert (out_1r / "metrics.npz").is_file()

    summary = json.loads((out_1r / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_exposures"] == 4  # did NOT inherit saved val_windows_per_obs=1!
    n_modes = int(summary["config"]["modes"])
    assert n_modes == 702
    cmd_scale = np.asarray(summary["command_scale_nm"], dtype=np.float64)
    assert cmd_scale.shape == (n_modes,)

    with np.load(out_1r / "metrics.npz") as npz:
        np.testing.assert_allclose(npz["command_scale_nm"], cmd_scale, rtol=1e-12, atol=1e-12)
        for regime in ("multimae", "full_dm_dropout"):
            sec = summary[regime]
            rmse_vec = np.asarray(sec["dm_mode_rmse_nm"], dtype=np.float64)
            norm_vec = np.asarray(sec["dm_mode_norm_rmse"], dtype=np.float64)
            assert rmse_vec.shape == (n_modes,)
            assert np.all(np.isfinite(rmse_vec))
            assert math.isfinite(sec["dm_norm_mse"])
            assert math.isfinite(sec["spots_asinh_mse"])
            assert math.isfinite(sec["spots_electrons_rmse"])

            # (b) Exact modal RSS / RMS / normalized identities
            expected_rss = math.sqrt(float(np.sum(rmse_vec**2)))
            expected_rms = expected_rss / math.sqrt(float(n_modes))
            assert sec["dm_total_wavefront_rmse_nm"] == pytest.approx(expected_rss, rel=1e-6, abs=1e-7)
            assert sec["dm_opd_rmse_nm"] == pytest.approx(expected_rms, rel=1e-6, abs=1e-7)
            np.testing.assert_allclose(norm_vec, rmse_vec / cmd_scale, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(npz[f"{regime}_dm_mode_rmse_nm"], rmse_vec, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(npz[f"{regime}_dm_mode_norm_rmse"], norm_vec, rtol=1e-12, atol=1e-12)

        # (c) full_dm_dropout evaluates all N_exp * T = 16 frames with 0 visible DM frames and separates from multimae
        assert summary["full_dm_dropout"]["dm_hidden_frames"] == 4 * 4
        assert summary["multimae"]["dm_hidden_frames"] <= summary["full_dm_dropout"]["dm_hidden_frames"]
        mm_vec = np.asarray(summary["multimae"]["dm_mode_rmse_nm"], dtype=np.float64)
        drop_vec = np.asarray(summary["full_dm_dropout"]["dm_mode_rmse_nm"], dtype=np.float64)
        assert not np.allclose(mm_vec, drop_vec, rtol=1e-5, atol=1e-5)

        # (d) by_campaign stratification & exact weighted SSE conservation across campaigns
        by_camp = summary["by_campaign"]
        assert set(by_camp.keys()) == {"reference_profile", "intermediate_profile"}
        for regime in ("multimae", "full_dm_dropout"):
            total_frames = 0
            weighted_sse = np.zeros(n_modes, dtype=np.float64)
            for camp in ("reference_profile", "intermediate_profile"):
                c_sec = by_camp[camp][regime]
                assert c_sec["num_exposures"] == 2
                c_rmse = np.asarray(c_sec["dm_mode_rmse_nm"], dtype=np.float64)
                assert c_rmse.shape == (n_modes,)
                np.testing.assert_allclose(
                    npz[f"by_campaign_{camp}_{regime}_dm_mode_rmse_nm"], c_rmse, rtol=1e-12, atol=1e-12
                )
                n_fr = int(c_sec["dm_hidden_frames"])
                total_frames += n_fr
                weighted_sse += float(n_fr) * (c_rmse**2)
            assert total_frames == int(summary[regime]["dm_hidden_frames"])
            all_rmse = np.asarray(summary[regime]["dm_mode_rmse_nm"], dtype=np.float64)
            np.testing.assert_allclose(
                weighted_sse / float(total_frames), all_rmse**2, rtol=1e-12, atol=1e-12
            )

    # (a) Analytical single-mode perturbation: add +delta_nm purely to predicted DM mode m_0
    m_0 = 17
    delta_nm = 12.5
    captured_m0_errs: list[torch.Tensor] = []
    seen_res_ids: set[int] = set()
    res_order: list[int] = []
    orig_accum = psfr_runners.accumulate_pretrain_eval_step

    def _capture_full_drop_m0(accum, **kwargs):  # type: ignore[no-untyped-def]
        res = kwargs["result"]
        rid = id(res)
        if rid not in seen_res_ids:
            seen_res_ids.add(rid)
            res_order.append(rid)
            # Every exposure runs multimae (even index) then full_dm_dropout (odd index).
            if len(res_order) % 2 == 0:
                hid_dm = res["hidden_rows"]["dm"]
                pred_nm = res["telemetry_predictions"]["dm"].detach().to(device="cpu", dtype=torch.float64)
                true_nm = select_rows(kwargs["commands"], hid_dm).detach().to(device="cpu", dtype=torch.float64)
                captured_m0_errs.append((pred_nm - true_nm)[..., m_0].reshape(-1))
        return orig_accum(accum, **kwargs)

    out_pert = tmp_path / "eval_pert"
    offset = torch.zeros(n_modes, dtype=torch.float64)
    offset[m_0] = delta_nm
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(psfr_runners, "accumulate_pretrain_eval_step", _capture_full_drop_m0)
        pert_summary = run_psfr_pretrain_eval(
            parse_args(
                [
                    "psfr",
                    "pretrain",
                    "--eval-only",
                    "--checkpoint",
                    str(ckpt),
                    "--val-manifest",
                    str(val_csv),
                    "--eval-output-dir",
                    str(out_pert),
                    "--device",
                    "cpu",
                ]
            ),
            dm_prediction_offset_nm=offset,
        )
    base_err_m0 = torch.cat(captured_m0_errs, dim=0)
    assert base_err_m0.numel() == 16
    expected_m0_rmse = float(torch.sqrt(torch.mean((base_err_m0 + delta_nm) ** 2)).item())
    pert_drop_rmse = np.asarray(pert_summary["full_dm_dropout"]["dm_mode_rmse_nm"], dtype=np.float64)
    base_drop_rmse = np.asarray(summary["full_dm_dropout"]["dm_mode_rmse_nm"], dtype=np.float64)
    assert pert_drop_rmse[m_0] == pytest.approx(expected_m0_rmse, rel=0.0, abs=1e-7)
    other_mask = np.ones(n_modes, dtype=bool)
    other_mask[m_0] = False
    np.testing.assert_allclose(pert_drop_rmse[other_mask], base_drop_rmse[other_mask], rtol=0.0, atol=1e-7)

    # (f) TensorBoard rank-0 logging check & always-on in-process non-zero rank silence check
    ea = EventAccumulator(str(tb_1r), size_guidance={"images": 0, "scalars": 0})
    ea.Reload()
    assert "eval/dm_mode_rmse_nm" in set(ea.Tags().get("images", []))
    scalar_tags = set(ea.Tags().get("scalars", []))
    assert "eval/multimae/dm_opd_rmse_nm" in scalar_tags
    assert "eval/full_dm_dropout/dm_total_wavefront_rmse_nm" in scalar_tags

    rank1_out = tmp_path / "eval_rank1_out"
    rank1_tb = tmp_path / "eval_rank1_tb"
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(
            psfr_runners,
            "setup_distributed",
            lambda _dev="auto": (False, 1, 1, 1, torch.device("cpu")),
        )
        run_psfr_pretrain_eval(
            parse_args(
                [
                    "psfr",
                    "pretrain",
                    "--eval-only",
                    "--checkpoint",
                    str(ckpt),
                    "--val-manifest",
                    str(val_csv),
                    "--eval-output-dir",
                    str(rank1_out),
                    "--tb-logdir",
                    str(rank1_tb),
                    "--device",
                    "cpu",
                ]
            )
        )
    assert not rank1_out.exists()
    assert not rank1_tb.exists()


@pytest.mark.ddp
def test_ddp_psfr_pretrain_eval_only_two_rank_gloo_parity(tmp_path: Path) -> None:
    import json
    import numpy as np
    import torch.multiprocessing as mp
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import parse_args
    from ultimate_project.training import run_psfr_pretrain_eval

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for DDP pretrain eval-only test")

    port_eval = _require_loopback_tcp_port()
    ckpt, val_csv = _build_pretrain_eval_fixture(tmp_path)

    out_1r = tmp_path / "eval_1r"
    summary = run_psfr_pretrain_eval(
        parse_args(
            [
                "psfr",
                "pretrain",
                "--eval-only",
                "--checkpoint",
                str(ckpt),
                "--val-manifest",
                str(val_csv),
                "--eval-output-dir",
                str(out_1r),
                "--device",
                "cpu",
            ]
        )
    )

    out_2r = tmp_path / "eval_2r"
    ddp_tb_root = tmp_path / "eval_2r_tb_ranks"
    eval_2r_ns = parse_args(
        [
            "psfr",
            "pretrain",
            "--eval-only",
            "--checkpoint",
            str(ckpt),
            "--val-manifest",
            str(val_csv),
            "--eval-output-dir",
            str(out_2r),
            "--tb-logdir",
            str(ddp_tb_root / "placeholder"),
            "--device",
            "cpu",
        ]
    )
    mp.spawn(
        _ddp_pretrain_eval_worker,
        args=(2, port_eval, vars(eval_2r_ns), ddp_tb_root),
        nprocs=2,
        join=True,
    )
    assert (out_2r / "summary.json").is_file()
    assert (out_2r / "metrics.npz").is_file()
    assert (ddp_tb_root / "rank_0").is_dir()
    assert len(list((ddp_tb_root / "rank_0").glob("events.out.tfevents.*"))) == 1
    assert not (ddp_tb_root / "rank_1").exists()

    ea_2r = EventAccumulator(str(ddp_tb_root / "rank_0"), size_guidance={"images": 0, "scalars": 0})
    ea_2r.Reload()
    assert "eval/dm_mode_rmse_nm" in set(ea_2r.Tags().get("images", []))

    summary_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    for regime in ("multimae", "full_dm_dropout"):
        for scalar_k in (
            "dm_opd_rmse_nm",
            "dm_total_wavefront_rmse_nm",
            "dm_norm_mse",
            "spots_asinh_mse",
            "spots_electrons_rmse",
        ):
            assert summary_2r[regime][scalar_k] == pytest.approx(
                summary[regime][scalar_k], rel=1e-6, abs=1e-7
            )
        np.testing.assert_allclose(
            summary_2r[regime]["dm_mode_rmse_nm"],
            summary[regime]["dm_mode_rmse_nm"],
            rtol=1e-6,
            atol=1e-7,
        )
        for camp in ("reference_profile", "intermediate_profile"):
            np.testing.assert_allclose(
                summary_2r["by_campaign"][camp][regime]["dm_mode_rmse_nm"],
                summary["by_campaign"][camp][regime]["dm_mode_rmse_nm"],
                rtol=1e-6,
                atol=1e-7,
            )


def test_command_scale_input_normalization_and_checkpoint_preservation(tmp_path: Path) -> None:
    """Verify per-mode DM command_scale input normalization, transfer preservation, and legacy backfill."""
    import numpy as np
    from ultimate_project.cli import parse_args
    from ultimate_project.data import read_exposures, read_supervised_exposures, training_scales
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.training.optimizers import (
        partition_exposure_parameters,
        partition_pretrainer_parameters,
    )
    from ultimate_project.training.psfr_runners import (
        run_psfr_pretrain,
        run_psfr_pretrain_eval,
        run_psfr_train,
    )

    cfg = _mini_config(
        frame_size=28,
        patch_grid=4,
        modes=8,
        command_tokens=2,
        dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        stamp=8,
        fft_size=64,
    )
    pupil = torch.ones(32, 32)

    # 1. Invalid command_scale values fail fast on both PSFReconstructionTransformer and TubeMaskPretrainer.
    for bad_scale in (0.0, -2.0, float("nan"), float("inf"), [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]):
        with pytest.raises(ValueError, match="scale"):
            PSFReconstructionTransformer(pupil, cfg, command_scale=bad_scale)
        with pytest.raises(ValueError, match="scale"):
            TubeMaskPretrainer(PSFReconstructionTransformer(pupil, cfg), command_scale=bad_scale)

    # 2. Exact power-of-two scale invariance, zero-command invariance, and buffer-only parameter partitioning.
    pow2_scale = torch.tensor([512.0, 256.0, 128.0, 64.0, 32.0, 16.0, 4.0, 2.0], dtype=torch.float32)
    torch.manual_seed(404)
    model_unit = PSFReconstructionTransformer(pupil, cfg).eval()
    torch.manual_seed(404)
    model_scaled = PSFReconstructionTransformer(pupil, cfg, command_scale=pow2_scale).eval()

    assert "encoder.spatial.command_scale" in model_scaled.state_dict()
    assert not any(name.endswith("command_scale") for name, _ in model_scaled.named_parameters())
    m_u, d_u, nd_u = partition_exposure_parameters(model_unit)
    m_s, d_s, nd_s = partition_exposure_parameters(model_scaled)
    assert (len(m_u), len(d_u), len(nd_u)) == (len(m_s), len(d_s), len(nd_s))

    # TubeMaskPretrainer inherits model.encoder.spatial.command_scale when command_scale is omitted,
    # and syncs encoder.spatial.command_scale when command_scale is supplied explicitly.
    pre_inherit = TubeMaskPretrainer(PSFReconstructionTransformer(pupil, cfg, command_scale=pow2_scale))
    torch.testing.assert_close(pre_inherit.command_scale, pow2_scale, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pre_inherit.encoder.spatial.command_scale, pow2_scale, rtol=0.0, atol=0.0)
    pre_sync = TubeMaskPretrainer(PSFReconstructionTransformer(pupil, cfg), command_scale=pow2_scale)
    torch.testing.assert_close(pre_sync.command_scale, pow2_scale, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pre_sync.encoder.spatial.command_scale, pow2_scale, rtol=0.0, atol=0.0)
    pm_i, pd_i, pnd_i = partition_pretrainer_parameters(pre_inherit)
    assert len(pm_i) + len(pd_i) + len(pnd_i) == sum(1 for _ in pre_inherit.parameters())

    torch.manual_seed(505)
    frames = torch.rand(2, 3, 28, 28)
    cmds_unit = torch.randn(2, 3, cfg.modes)
    cmds_nm = cmds_unit * pow2_scale
    cmds_zero = torch.zeros_like(cmds_unit)
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [3.5, -2.0, 2200.0]]]).expand(2, -1, -1)

    with torch.no_grad():
        mem_u = model_unit.encode(frames, cmds_unit)
        mem_s = model_scaled.encode(frames, cmds_nm)
        torch.testing.assert_close(mem_s.subapertures, mem_u.subapertures, rtol=0.0, atol=0.0)
        torch.testing.assert_close(mem_s.commands, mem_u.commands, rtol=0.0, atol=0.0)

        out_u = model_unit(frames, cmds_unit, queries)
        out_s = model_scaled(frames, cmds_nm, queries)
        torch.testing.assert_close(out_s["phase_j_rad"], out_u["phase_j_rad"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_s["psf"], out_u["psf"], rtol=0.0, atol=0.0)

        out_z_u = model_unit(frames, cmds_zero, queries)
        out_z_s = model_scaled(frames, cmds_zero, queries)
        torch.testing.assert_close(out_z_s["phase_j_rad"], out_z_u["phase_j_rad"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_z_s["psf"], out_z_u["psf"], rtol=0.0, atol=0.0)

    # 3. End-to-end pretrain -> supervised --pretrained-encoder preservation vs. fresh supervised fitting
    #    plus legacy checkpoint backfill across pretrain --eval-only, train --pretrained-encoder, and eval.
    pupil_256 = torch.zeros(256, 256, dtype=torch.float32)
    pupil_256[0:16, 0:16] = 1.0
    pre_dir_0 = tmp_path / "pre_0"
    pre_dir_1 = tmp_path / "pre_1"
    sup_dir_0 = tmp_path / "sup_0"
    val_dir_0 = tmp_path / "val_0"
    _write_mini_supervised_specula_exposure(
        pre_dir_0, pupil_256, seed=101, run_id="run_pre_0", t_steps=3, n_fields=20
    )
    _write_mini_supervised_specula_exposure(
        pre_dir_1, pupil_256, seed=102, run_id="run_pre_1", t_steps=3, n_fields=20
    )
    _write_mini_supervised_specula_exposure(
        sup_dir_0, pupil_256, seed=203, run_id="run_sup_0", t_steps=3, n_fields=20
    )
    _write_mini_supervised_specula_exposure(
        val_dir_0, pupil_256, seed=304, run_id="run_val_0", t_steps=3, n_fields=20
    )
    # Rescale sup_dir_0 DM commands by 10x so Stage-1 and Stage-2 manifests have distinct DM RMS scales!
    sup_dm = np.load(sup_dir_0 / "dm_commands.npy")
    np.save(sup_dir_0 / "dm_commands.npy", sup_dm * 10.0)

    pre_csv = tmp_path / "pre_train.csv"
    pre_csv.write_text(
        "exposure_dir,max_wind_mps\npre_0,12.0\npre_1,14.0\n",
        encoding="utf-8",
    )
    sup_csv = tmp_path / "sup_train.csv"
    sup_csv.write_text("exposure_dir\nsup_0\n", encoding="utf-8")
    val_csv = tmp_path / "val.csv"
    val_csv.write_text("exposure_dir,max_wind_mps\nval_0,11.0\n", encoding="utf-8")

    expected_pre_dm_scale = torch.as_tensor(
        training_scales(read_exposures(pre_csv), [], 702, cadence_s=0.002, delay_steps=1)["dm"],
        dtype=torch.float32,
    )
    expected_sup_dm_scale = torch.as_tensor(
        training_scales(
            read_supervised_exposures(sup_csv, reject_long_psf=True), [], 702, cadence_s=0.002, delay_steps=1
        )["dm"],
        dtype=torch.float32,
    )
    assert not torch.allclose(expected_pre_dm_scale, expected_sup_dm_scale)

    pre_ckpt = tmp_path / "pre.pt"
    run_psfr_pretrain(
        parse_args(
            [
                "psfr",
                "pretrain",
                str(pre_csv),
                "--checkpoint",
                str(pre_ckpt),
                "--subaperture-pitch-m",
                "0.24757",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--frame-chunk",
                "2",
                "--epochs",
                "1",
                "--grad-accum",
                "2",
                "--no-probes",
                "--device",
                "cpu",
            ]
        )
    )
    pre_saved = torch.load(pre_ckpt, map_location="cpu", weights_only=True)
    torch.testing.assert_close(pre_saved["encoder"]["spatial.command_scale"], expected_pre_dm_scale, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        pre_saved["pretrainer"]["encoder.spatial.command_scale"], expected_pre_dm_scale, rtol=0.0, atol=0.0
    )

    # Stage-2 with --pretrained-encoder MUST preserve Stage-1's command_scale bitwise!
    sup_transfer_ckpt = tmp_path / "sup_transfer.pt"
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(sup_csv),
                "--val-manifest",
                str(val_csv),
                "--pretrained-encoder",
                str(pre_ckpt),
                "--checkpoint",
                str(sup_transfer_ckpt),
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--val-queries",
                "4",
                "--epochs",
                "1",
                "--grad-accum",
                "1",
                "--no-probes",
                "--device",
                "cpu",
            ]
        )
    )
    sup_transfer_saved = torch.load(sup_transfer_ckpt, map_location="cpu", weights_only=True)
    torch.testing.assert_close(
        sup_transfer_saved["model"]["encoder.spatial.command_scale"], expected_pre_dm_scale, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        sup_transfer_saved["encoder"]["spatial.command_scale"], expected_pre_dm_scale, rtol=0.0, atol=0.0
    )

    # Fresh Stage-2 without --pretrained-encoder MUST fit sup_csv's DM command_scale!
    sup_fresh_ckpt = tmp_path / "sup_fresh.pt"
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(sup_csv),
                "--checkpoint",
                str(sup_fresh_ckpt),
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--epochs",
                "1",
                "--grad-accum",
                "1",
                "--no-probes",
                "--device",
                "cpu",
            ]
        )
    )
    sup_fresh_saved = torch.load(sup_fresh_ckpt, map_location="cpu", weights_only=True)
    torch.testing.assert_close(
        sup_fresh_saved["model"]["encoder.spatial.command_scale"], expected_sup_dm_scale, rtol=0.0, atol=0.0
    )

    # Legacy checkpoints without command_scale buffer keys load cleanly with unit fallback scale.
    legacy_pre_ckpt = tmp_path / "legacy_pre.pt"
    legacy_pre_payload = dict(pre_saved)
    legacy_pre_payload["encoder"] = {
        k: v for k, v in pre_saved["encoder"].items() if k != "spatial.command_scale"
    }
    legacy_pre_payload["pretrainer"] = {
        k: v for k, v in pre_saved["pretrainer"].items() if k != "encoder.spatial.command_scale"
    }
    torch.save(legacy_pre_payload, legacy_pre_ckpt)

    run_psfr_pretrain_eval(
        parse_args(
            [
                "psfr",
                "pretrain",
                "--eval-only",
                "--checkpoint",
                str(legacy_pre_ckpt),
                "--val-manifest",
                str(val_csv),
                "--eval-output-dir",
                str(tmp_path / "legacy_pre_eval"),
                "--device",
                "cpu",
            ]
        )
    )
    assert (tmp_path / "legacy_pre_eval" / "summary.json").is_file()

    legacy_sup_ckpt = tmp_path / "legacy_sup.pt"
    legacy_sup_payload = dict(sup_fresh_saved)
    legacy_sup_payload["model"] = {
        k: v for k, v in sup_fresh_saved["model"].items() if k != "encoder.spatial.command_scale"
    }
    torch.save(legacy_sup_payload, legacy_sup_ckpt)

    run_psfr_eval(
        parse_args(
            [
                "psfr",
                "eval",
                str(val_csv),
                "--checkpoint",
                str(legacy_sup_ckpt),
                "--output-dir",
                str(tmp_path / "legacy_sup_eval"),
                "--device",
                "cpu",
            ]
        )
    )
    assert (tmp_path / "legacy_sup_eval" / "summary.json").is_file()


def test_suggest_psfr_lr_window_analytical_sigmoid_invariances_and_guards() -> None:
    """Verify zero-phase log-LR smoothing, steepest-descent-to-knee window, affine/shelf invariances, and val ceiling."""
    import numpy as np
    from ultimate_project.training.psfr_sweep import _suggest_psfr_lr_window
    from ultimate_project.training.schedules import exp_lr

    lr_min = 1e-6
    lr_max = 3e-2
    n_steps = 200
    lr_0 = 6e-4

    def _multimae_curve(lr_val: float) -> tuple[float, float, float]:
        sig = 1.0 / (1.0 + (lr_val / lr_0) ** 3.5)
        spots = 1.30 + 2.24 * sig  # 3.54 -> 1.30 (asinh(electrons) background resolution)
        dm = 1.00 + 0.10 * sig  # 1.10 -> 1.00 (unit-variance normalized DM)
        return spots + dm, spots, dm  # 4.64 -> 2.30 flat shelf across [2e-3, 3e-2]

    def _build_records(
        lrs_seq: list[float],
        *,
        scale: float = 1.0,
        offset: float = 0.0,
        beta_recorded: float = 0.98,
        val_min_idx: int | None = None,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        ema = 0.0
        for step_idx, lr_val in enumerate(lrs_seq):
            total, spots, dm = _multimae_curve(lr_val)
            raw_loss = scale * total + offset
            ema = beta_recorded * ema + (1.0 - beta_recorded) * raw_loss
            smooth_lagged = ema / (1.0 - beta_recorded ** (step_idx + 1))
            val_loss: float | None = None
            if val_min_idx is not None and (step_idx % 10 == 0 or step_idx == val_min_idx):
                dist_dec = abs(math.log10(lr_val / lrs_seq[val_min_idx]))
                val_loss = scale * (2.40 + 1.5 * (dist_dec**2)) + offset
            rows.append(
                {
                    "step": step_idx,
                    "lr": lr_val,
                    "train_loss": raw_loss,
                    "smooth_train_loss": smooth_lagged,
                    "spots_loss": spots,
                    "dm_loss": dm,
                    "val_loss": val_loss,
                }
            )
        return rows

    base_lrs = [exp_lr(i, n_steps, lr_min, lr_max) for i in range(n_steps)]
    base_records = _build_records(base_lrs, beta_recorded=0.98)
    sugg = _suggest_psfr_lr_window(base_records, lr_min=lr_min, objective="pretrain", diverged=False)

    assert sugg["objective"] == "pretrain"
    assert sugg["num_steps_completed"] == n_steps
    assert sugg["diverged"] is False
    assert sugg["lr_low"] <= lr_0 <= sugg["lr_high"] <= 1e-2
    assert sugg["lr_high"] < lr_max
    assert sugg["anchor_lr"] == pytest.approx(math.sqrt(sugg["lr_low"] * sugg["lr_high"]), rel=1e-6)
    assert len(sugg["test_lrs"]) == 4
    assert sugg["test_lrs"][0] == pytest.approx(sugg["lr_low"], rel=1e-12)
    assert sugg["test_lrs"][-1] == pytest.approx(sugg["lr_high"], rel=1e-12)

    # Positive affine loss-rescaling invariance (e.g. supervised vs pretrain loss magnitudes)
    rescaled_records = _build_records(base_lrs, scale=0.02, offset=0.01, beta_recorded=0.98)
    sugg_affine = _suggest_psfr_lr_window(rescaled_records, lr_min=lr_min, objective="supervised", diverged=False)
    assert sugg_affine["lr_low"] == pytest.approx(sugg["lr_low"], rel=1e-6)
    assert sugg_affine["lr_high"] == pytest.approx(sugg["lr_high"], rel=1e-6)
    assert sugg_affine["anchor_lr"] == pytest.approx(sugg["anchor_lr"], rel=1e-6)

    # High-LR flat-shelf extension invariance (extending 3e-2 -> 1e-1 at matching log-LR density)
    log_step = math.log(lr_max / lr_min) / float(n_steps - 1)
    n_ext = int(round(math.log(1e-1 / lr_min) / log_step)) + 1
    ext_lrs = [lr_min * math.exp(i * log_step) for i in range(n_ext)]
    assert ext_lrs[-1] == pytest.approx(1e-1, rel=5e-2)
    ext_records = _build_records(ext_lrs, beta_recorded=0.98)
    sugg_ext = _suggest_psfr_lr_window(ext_records, lr_min=lr_min, objective="pretrain", diverged=False)
    assert sugg_ext["lr_low"] == pytest.approx(sugg["lr_low"], rel=5e-2)
    assert sugg_ext["lr_high"] == pytest.approx(sugg["lr_high"], rel=5e-2)

    # Sparse val_loss minimum upper-ceiling capping (minimum at ~1.2e-3 caps lr_high <= 1.2e-3)
    val_cap_idx = max(i for i, lr_v in enumerate(base_lrs) if lr_v <= 1.2e-3)
    val_cap_lr = base_lrs[val_cap_idx]
    val_records = _build_records(base_lrs, beta_recorded=0.98, val_min_idx=val_cap_idx)
    sugg_val = _suggest_psfr_lr_window(val_records, lr_min=lr_min, objective="pretrain", diverged=False)
    assert sugg_val["lr_high"] <= val_cap_lr + 1e-15
    assert sugg_val["lr_high"] <= 1.2e-3
    assert sugg_val["lr_low"] <= sugg_val["lr_high"]
    assert sugg_val["anchor_lr"] == pytest.approx(math.sqrt(sugg_val["lr_low"] * sugg_val["lr_high"]), rel=1e-6)

    # Early val_loss minimum below lr_low triggers safe fallback [eta_ceil/4, eta_ceil]
    early_val_idx = max(i for i, lr_v in enumerate(base_lrs) if lr_v <= 2e-4)
    early_val_lr = base_lrs[early_val_idx]
    early_val_records = _build_records(base_lrs, beta_recorded=0.98, val_min_idx=early_val_idx)
    sugg_early_val = _suggest_psfr_lr_window(early_val_records, lr_min=lr_min, objective="pretrain", diverged=False)
    assert sugg_early_val["lr_high"] == pytest.approx(early_val_lr, rel=1e-12)
    assert sugg_early_val["lr_low"] == pytest.approx(early_val_lr / 4.0, rel=1e-12)
    assert sugg_early_val["anchor_lr"] == pytest.approx(
        math.sqrt(sugg_early_val["lr_low"] * sugg_early_val["lr_high"]), rel=1e-6
    )

    # Step-0 immediate divergence fallback and short (<10-step) trace guard
    sugg_empty = _suggest_psfr_lr_window([], lr_min=2e-5, objective="pretrain", diverged=True)
    assert sugg_empty["diverged"] is True
    assert sugg_empty["diverged_immediately"] is True
    assert sugg_empty["num_steps_completed"] == 0
    assert sugg_empty["lr_low"] == pytest.approx(5e-6)
    assert sugg_empty["lr_high"] == pytest.approx(2e-5)
    assert sugg_empty["anchor_lr"] == pytest.approx(2e-5)

    short_records = [
        {"step": i, "lr": float(lr_v), "smooth_train_loss": 4.0 - 0.3 * i, "val_loss": None}
        for i, lr_v in enumerate(np.geomspace(1e-5, 1e-3, 5))
    ]
    sugg_short = _suggest_psfr_lr_window(short_records, lr_min=1e-5, objective="supervised", diverged=False)
    assert sugg_short["num_steps_completed"] == 5
    assert sugg_short["lr_high"] == pytest.approx(1e-3, rel=1e-12)
    assert sugg_short["lr_low"] == pytest.approx(2.5e-4, rel=1e-12)
    assert sugg_short["anchor_lr"] == pytest.approx(math.sqrt(2.5e-4 * 1e-3), rel=1e-6)


def test_psfr_lr_range_recompute_only_cli_roundtrip_and_guards(tmp_path: Path) -> None:
    """Verify manifest-free CPU --recompute-only CSV/JSON refresh, column/metadata preservation, TB isolation, and guards."""
    import csv
    import hashlib
    import json
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import main as cli_main
    from ultimate_project.training.psfr_sweep import run_psfr_lr_range
    from ultimate_project.training.schedules import exp_lr

    lr_min = 1e-6
    lr_max = 3e-2
    n_steps = 200
    lr_0 = 6e-4
    fieldnames = [
        "step",
        "lr",
        "train_loss",
        "smooth_train_loss",
        "spots_loss",
        "dm_loss",
        "muon_grad_norm",
        "adamw_grad_norm",
        "val_loss",
    ]

    orig_rows: list[dict[str, str]] = []
    expected_smooth_090: list[float] = []
    ema_098 = 0.0
    ema_090 = 0.0
    for step_idx in range(n_steps):
        lr_val = exp_lr(step_idx, n_steps, lr_min, lr_max)
        sig = 1.0 / (1.0 + (lr_val / lr_0) ** 3.5)
        spots = 1.30 + 2.24 * sig
        dm = 1.00 + 0.10 * sig
        raw_loss = spots + dm
        ema_098 = 0.98 * ema_098 + 0.02 * raw_loss
        smooth_098 = ema_098 / (1.0 - 0.98 ** (step_idx + 1))
        ema_090 = 0.90 * ema_090 + 0.10 * raw_loss
        expected_smooth_090.append(ema_090 / (1.0 - 0.90 ** (step_idx + 1)))
        orig_rows.append(
            {
                "step": str(step_idx),
                "lr": repr(lr_val),
                "train_loss": repr(raw_loss),
                "smooth_train_loss": repr(smooth_098),
                "spots_loss": repr(spots),
                "dm_loss": repr(dm),
                "muon_grad_norm": f"{0.42 + 0.001 * step_idx:.6f}",
                "adamw_grad_norm": f"{1.15 + 0.002 * step_idx:.6f}",
                "val_loss": "",
            }
        )

    outdir = tmp_path / "lrr_recompute"
    outdir.mkdir()
    csv_path = outdir / "psfr_lr_range.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(orig_rows)

    stale_json = {
        "objective": "pretrain",
        "anchor_lr": 0.03,
        "lr_low": 0.0075,
        "lr_high": 0.03,
        "test_lrs": [0.0075, 0.015, 0.03],
        "num_steps_completed": n_steps,
        "diverged": False,
    }
    json_path = outdir / "psfr_lr_suggestion.json"
    json_path.write_text(json.dumps(stale_json, indent=2) + "\n", encoding="utf-8")

    # Pre-existing TB directory must remain untouched when --tb-logdir is omitted.
    existing_tb = outdir / "tb_existing"
    existing_tb.mkdir()
    sentinel_tb = existing_tb / "events.out.tfevents.sentinel"
    sentinel_tb.write_bytes(b"existing-tb-bytes")
    tb_before = (sentinel_tb.stat().st_mtime_ns, hashlib.sha256(sentinel_tb.read_bytes()).hexdigest())

    # 1. Manifest-free CLI --recompute-only (no --objective, default --lr-beta 0.90)
    assert cli_main(["psfr", "lr-range", "--recompute-only", "--outdir", str(outdir)]) == 0
    assert (sentinel_tb.stat().st_mtime_ns, hashlib.sha256(sentinel_tb.read_bytes()).hexdigest()) == tb_before
    assert list(existing_tb.iterdir()) == [sentinel_tb]

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert list(reader.fieldnames or []) == fieldnames
        refreshed_rows = list(reader)
    assert len(refreshed_rows) == n_steps
    for i, (orig, new_row) in enumerate(zip(orig_rows, refreshed_rows, strict=True)):
        assert float(new_row["smooth_train_loss"]) == pytest.approx(expected_smooth_090[i], rel=0.0, abs=1e-7)
        for col in fieldnames:
            if col != "smooth_train_loss":
                assert new_row[col] == orig[col]

    refreshed_sugg = json.loads(json_path.read_text(encoding="utf-8"))
    assert refreshed_sugg["objective"] == "pretrain"
    assert refreshed_sugg["diverged"] is False
    assert refreshed_sugg["num_steps_completed"] == n_steps
    assert refreshed_sugg["lr_low"] <= lr_0 <= refreshed_sugg["lr_high"] <= 1e-2
    assert refreshed_sugg["lr_high"] < lr_max
    assert refreshed_sugg["anchor_lr"] == pytest.approx(
        math.sqrt(refreshed_sugg["lr_low"] * refreshed_sugg["lr_high"]), rel=1e-6
    )

    # 2. Header-based "pretrain" inference without prior JSON + explicit --tb-logdir summary logging
    no_json_dir = tmp_path / "lrr_no_json"
    no_json_dir.mkdir()
    (no_json_dir / "psfr_lr_range.csv").write_bytes(csv_path.read_bytes())
    tb_recomp = tmp_path / "tb_recomp"
    assert (
        cli_main(
            [
                "psfr",
                "lr-range",
                "--recompute-only",
                "--outdir",
                str(no_json_dir),
                "--tb-logdir",
                str(tb_recomp),
            ]
        )
        == 0
    )
    inferred_sugg = json.loads((no_json_dir / "psfr_lr_suggestion.json").read_text(encoding="utf-8"))
    assert inferred_sugg["objective"] == "pretrain"
    assert inferred_sugg["diverged"] is False
    assert inferred_sugg["lr_low"] == pytest.approx(refreshed_sugg["lr_low"], rel=1e-12)
    assert inferred_sugg["lr_high"] == pytest.approx(refreshed_sugg["lr_high"], rel=1e-12)

    ea = EventAccumulator(str(tb_recomp), size_guidance={"scalars": 0, "tensors": 0})
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))
    for req_tag in (
        "lr_range/suggested_lr_low",
        "lr_range/suggested_lr_high",
        "lr_range/anchor_lr",
        "lr_range/diverged",
    ):
        assert req_tag in scalar_tags
    assert ea.Scalars("lr_range/suggested_lr_low")[-1].value == pytest.approx(inferred_sugg["lr_low"], rel=1e-6)
    assert ea.Scalars("lr_range/suggested_lr_high")[-1].value == pytest.approx(inferred_sugg["lr_high"], rel=1e-6)
    assert "lr_range/suggestion/text_summary" in set(ea.Tags().get("tensors", []))

    # Explicit --objective override supersedes existing JSON / header inference
    assert (
        cli_main(
            [
                "psfr",
                "lr-range",
                "--recompute-only",
                "--objective",
                "supervised",
                "--outdir",
                str(no_json_dir),
            ]
        )
        == 0
    )
    override_sugg = json.loads((no_json_dir / "psfr_lr_suggestion.json").read_text(encoding="utf-8"))
    assert override_sugg["objective"] == "supervised"

    # 3. Direct runner ValueError guards: missing CSV, manifest + recompute_only conflict, missing required columns
    with pytest.raises(ValueError, match="Could not find LR-range CSV"):
        run_psfr_lr_range(types.SimpleNamespace(recompute_only=True, outdir=tmp_path / "does_not_exist"))

    with pytest.raises(ValueError, match="cannot be combined with a training manifest"):
        run_psfr_lr_range(
            types.SimpleNamespace(recompute_only=True, manifest=tmp_path / "train.csv", outdir=outdir)
        )

    bad_csv_dir = tmp_path / "bad_csv"
    bad_csv_dir.mkdir()
    (bad_csv_dir / "psfr_lr_range.csv").write_text("step,lr\n0,1e-5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        run_psfr_lr_range(types.SimpleNamespace(recompute_only=True, outdir=bad_csv_dir))


def test_psfr_train_sobol_summary_resolution_override_and_encoder_lr_scale(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from ultimate_project.cli import parse_args
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for supervised Sobol hand-off test")

    sobol_csv = tmp_path / "psfr_sobol_summary.csv"
    sobol_csv.write_text(
        "\n".join(
            [
                "trial,objective,lr,beta1,muon_momentum,weight_decay,steps_completed,diverged,train_loss_ema,val_loss",
                "0,supervised,9.0e-4,0.86,0.95,0.01,10,True,0.001,0.001",
                "1,supervised,1.2e-4,0.89,0.95,0.02,10,False,0.50,0.42",
                "5,supervised,2.7e-4,0.91,0.95,0.03,10,False,0.20,0.18",
                "2,supervised,2.4e-4,0.92,0.95,0.015,10,False,0.21,0.18",
                "3,supervised,3.0e-4,0.93,0.95,0.04,10,False,0.10,nan",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    all_div_csv = tmp_path / "all_diverged.csv"
    all_div_csv.write_text(
        "\n".join(
            [
                "trial,objective,lr,beta1,muon_momentum,weight_decay,steps_completed,diverged,train_loss_ema,val_loss",
                "0,supervised,1e-3,0.9,0.95,0.05,5,True,nan,0.1",
                "1,supervised,2e-3,0.9,0.95,0.05,5,False,nan,inf",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"sup_s_{i}", pupil, seed=1300 + i, run_id=f"sup_sobol_{i}", with_probe=False
        )
    train_csv = tmp_path / "train.csv"
    train_csv.write_text("exposure_dir\nsup_s_0\nsup_s_1\n", encoding="utf-8")

    # Reject bool or negative val_every_steps in direct runner call.
    for bad_ves in (True, -1):
        with pytest.raises(ValueError, match="val-every-steps"):
            run_psfr_train(
                SimpleNamespace(
                    manifest=train_csv,
                    checkpoint=tmp_path / "bad_ves.pt",
                    val_every_steps=bad_ves,
                    device="cpu",
                )
            )

    # Direct Namespace caller omitting lr/beta1/weight_decay (or setting them to None) falls back cleanly to (2e-4, 0.9, 0.05).
    ckpt_ns_fallback = tmp_path / "sup_ns_fallback.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            checkpoint=ckpt_ns_fallback,
            no_probes=True,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            grad_accum=1,
            max_steps=1,
            lr=None,
            beta1=None,
            weight_decay=None,
            device="cpu",
        )
    )
    saved_fb = torch.load(ckpt_ns_fallback, map_location="cpu", weights_only=True)
    assert saved_fb["schedule"]["lr"] == pytest.approx(2e-4)
    assert saved_fb["schedule"]["beta1"] == pytest.approx(0.9)
    assert saved_fb["schedule"]["weight_decay"] == pytest.approx(0.05)

    # Top-1 non-diverged Sobol resolution + --encoder-lr-scale 0.3 group LR scaling (0.3*lr vs 1.0*lr).
    ckpt_sobol = tmp_path / "sup_sobol.pt"
    base_cli = [
        "psfr",
        "train",
        str(train_csv),
        "--checkpoint",
        str(ckpt_sobol),
        "--no-probes",
        "--dim",
        "16",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--grad-accum",
        "1",
        "--warmup-fraction",
        "0.0",
        "--cooldown-fraction",
        "0.0",
        "--encoder-lr-scale",
        "0.3",
        "--max-steps",
        "1",
        "--device",
        "cpu",
    ]
    run_psfr_train(parse_args(base_cli + ["--sobol-summary", str(sobol_csv)]))
    saved = torch.load(ckpt_sobol, map_location="cpu", weights_only=True)
    assert saved["schedule"]["lr"] == pytest.approx(2.4e-4)
    assert saved["schedule"]["beta1"] == pytest.approx(0.92)
    assert saved["schedule"]["weight_decay"] == pytest.approx(0.015)
    assert saved["schedule"]["encoder_lr_scale"] == pytest.approx(0.3)

    muon_groups = saved["optimizers"]["muon"]["param_groups"]
    adamw_groups = saved["optimizers"]["adamw"]["param_groups"]
    assert len(muon_groups) == 2
    assert len(adamw_groups) == 4
    enc_muon = [g for g in muon_groups if g.get("role") == "encoder"]
    dec_muon = [g for g in muon_groups if g.get("role") == "decoder"]
    assert len(enc_muon) == 1 and len(dec_muon) == 1
    assert enc_muon[0]["lr"] == pytest.approx(0.3 * 2.4e-4)
    assert dec_muon[0]["lr"] == pytest.approx(2.4e-4)
    assert enc_muon[0]["weight_decay"] == pytest.approx(0.015)

    enc_adamw = [g for g in adamw_groups if g.get("role") == "encoder"]
    dec_adamw = [g for g in adamw_groups if g.get("role") == "decoder"]
    assert len(enc_adamw) == 2 and len(dec_adamw) == 2
    for g in enc_adamw:
        assert g["lr"] == pytest.approx(0.3 * 2.4e-4)
        assert g["betas"][0] == pytest.approx(0.92)
    for g in dec_adamw:
        assert g["lr"] == pytest.approx(2.4e-4)
        assert g["betas"][0] == pytest.approx(0.92)

    # Explicit CLI overrides (--lr, --beta1, --weight-decay) take precedence over --sobol-summary.
    ckpt_override = tmp_path / "sup_sobol_override.pt"
    ov_cli = list(base_cli)
    ov_cli[ov_cli.index("--checkpoint") + 1] = str(ckpt_override)
    run_psfr_train(
        parse_args(
            ov_cli
            + [
                "--sobol-summary",
                str(sobol_csv),
                "--lr",
                "4.0e-4",
                "--weight-decay",
                "0.07",
            ]
        )
    )
    saved_ov = torch.load(ckpt_override, map_location="cpu", weights_only=True)
    assert saved_ov["schedule"]["lr"] == pytest.approx(4.0e-4)
    assert saved_ov["schedule"]["beta1"] == pytest.approx(0.92)
    assert saved_ov["schedule"]["weight_decay"] == pytest.approx(0.07)
    ov_enc_muon = [g for g in saved_ov["optimizers"]["muon"]["param_groups"] if g.get("role") == "encoder"]
    ov_dec_muon = [g for g in saved_ov["optimizers"]["muon"]["param_groups"] if g.get("role") == "decoder"]
    assert ov_enc_muon[0]["lr"] == pytest.approx(0.3 * 4.0e-4)
    assert ov_dec_muon[0]["lr"] == pytest.approx(4.0e-4)

    # All-diverged Sobol CSV fails fast with ValueError.
    ckpt_fail = tmp_path / "sup_sobol_fail.pt"
    fail_cli = list(base_cli)
    fail_cli[fail_cli.index("--checkpoint") + 1] = str(ckpt_fail)
    with pytest.raises(ValueError, match="no non-diverged trials"):
        run_psfr_train(parse_args(fail_cli + ["--sobol-summary", str(all_div_csv)]))


def test_psfr_train_val_every_steps_and_idempotent_completed_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.training import (
        companion_checkpoint_path,
        companion_history_path,
        companion_probes_dir,
        psfr_runners,
        run_psfr_train,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for supervised mid-epoch val and idempotent resume test")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(6):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"tr_{i}", pupil, seed=1400 + i, run_id=f"sup_tr_run_{i}", with_probe=False
        )
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"va_{i}", pupil, seed=1450 + i, run_id=f"sup_va_run_{i}", with_probe=False
        )

    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir"] + [f"tr_{i}" for i in range(6)]) + "\n", encoding="utf-8")
    val_csv.write_text("\n".join(["exposure_dir"] + [f"va_{i}" for i in range(2)]) + "\n", encoding="utf-8")

    orig_eval_val = psfr_runners._evaluate_supervised_validation
    val_calls: list[int] = []

    def _spy_eval_val(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        val_calls.append(len(val_calls) + 1)
        return orig_eval_val(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "_evaluate_supervised_validation", _spy_eval_val)

    ckpt = tmp_path / "midval_sup.pt"
    tb_dir = tmp_path / "tb_midval_sup"
    cli_base = [
        "psfr",
        "train",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--checkpoint",
        str(ckpt),
        "--tb-logdir",
        str(tb_dir),
        "--dim",
        "16",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--val-queries",
        "4",
        "--grad-accum",
        "1",
        "--save-every-steps",
        "2",
        "--val-every-steps",
        "2",
        "--max-steps",
        "4",
        "--device",
        "cpu",
    ]
    assert cli_main(cli_base) == 0
    # 1 epoch = 6 updates; --max-steps 4 with --val-every-steps 2 validates at update 2 (step 1) and update 4 (step 3) only!
    assert len(val_calls) == 2

    best_ckpt = companion_checkpoint_path(ckpt, "best")
    stable_ckpt = companion_checkpoint_path(ckpt, "stable")
    history_path = companion_history_path(ckpt)
    probes_dir = companion_probes_dir(ckpt)
    assert ckpt.is_file()
    assert best_ckpt.is_file()
    assert stable_ckpt.is_file()
    assert history_path.is_file()
    assert probes_dir.is_dir() and list(probes_dir.glob("step_*.npz"))
    assert tb_dir.is_dir() and list(tb_dir.glob("events.out.tfevents.*"))

    records = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [int(r["global_step"]) for r in records] == [0, 1, 2, 3]
    assert "val_metrics" not in records[0]
    assert "val_metrics" in records[1]
    assert "val_metrics" not in records[2]
    assert "val_metrics" in records[3]
    for idx in (1, 3):
        vm = records[idx]["val_metrics"]
        for key in ("v_ref", "phase", "hellinger", "flux"):
            assert math.isfinite(vm[key])

    ea = EventAccumulator(str(tb_dir), size_guidance={"images": 0, "scalars": 0})
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))
    for tag in ("val/loss_ref_total", "val/loss_phase", "val/loss_hellinger", "val/loss_flux"):
        assert tag in scalar_tags
        assert [int(ev.step) for ev in ea.Scalars(tag)] == [1, 3]

    def _snapshot_artifacts() -> dict[str, tuple[int, bytes]]:
        snap: dict[str, tuple[int, bytes]] = {}
        for p in (ckpt, best_ckpt, stable_ckpt, history_path):
            snap[str(p)] = (p.stat().st_mtime_ns, p.read_bytes())
        for d in (probes_dir, tb_dir):
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    snap[str(f)] = (f.stat().st_mtime_ns, f.read_bytes())
        return snap

    before_snap = _snapshot_artifacts()
    capsys.readouterr()

    # Re-invoking --resume --max-steps 4 on completed checkpoint exits 0 with ZERO file/TB mutation.
    assert cli_main(cli_base + ["--resume"]) == 0
    out_msg = capsys.readouterr().out
    assert "already completed" in out_msg
    assert len(val_calls) == 2
    assert _snapshot_artifacts() == before_snap

    # Changing --val-every-steps on completed --resume is also idempotent and non-mutating.
    alt_val_cli = list(cli_base)
    alt_val_cli[alt_val_cli.index("--val-every-steps") + 1] = "1"
    assert cli_main(alt_val_cli + ["--resume"]) == 0
    assert len(val_calls) == 2
    assert _snapshot_artifacts() == before_snap

    # Shrinking --max-steps below completed global_step=4 MUST raise ValueError.
    shrink_cli = list(cli_base)
    shrink_cli[shrink_cli.index("--max-steps") + 1] = "2"
    with pytest.raises(ValueError):
        run_psfr_train(parse_args(shrink_cli + ["--resume"]))

    # --branch-from on a completed checkpoint at global_step >= total_updates MUST still raise ValueError.
    branch_cli = list(cli_base)
    branch_cli[branch_cli.index("--checkpoint") + 1] = str(tmp_path / "branch_completed.pt")
    with pytest.raises(ValueError):
        run_psfr_train(parse_args(branch_cli + ["--branch-from", str(ckpt)]))

    # Legacy checkpoint without "val_every_steps" in saved["schedule"] resumes idempotently without mismatch.
    legacy_ckpt = tmp_path / "legacy_sup.pt"
    legacy_state = torch.load(ckpt, map_location="cpu", weights_only=True)
    legacy_state["schedule"].pop("val_every_steps", None)
    torch.save(legacy_state, legacy_ckpt)
    legacy_cli = list(cli_base)
    legacy_cli[legacy_cli.index("--checkpoint") + 1] = str(legacy_ckpt)
    assert cli_main(legacy_cli + ["--resume"]) == 0

    # Epoch-boundary dedup & idempotency: 2 train exposures, grad_accum=1, --epochs 1, --val-every-steps 2 -> 1 val call total!
    val_calls.clear()
    ep_train_csv = tmp_path / "ep_train.csv"
    ep_train_csv.write_text("exposure_dir\ntr_0\ntr_1\n", encoding="utf-8")
    ep_ckpt = tmp_path / "ep_boundary_sup.pt"
    ep_cli = [
        "psfr",
        "train",
        str(ep_train_csv),
        "--val-manifest",
        str(val_csv),
        "--checkpoint",
        str(ep_ckpt),
        "--no-probes",
        "--dim",
        "16",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--val-queries",
        "4",
        "--grad-accum",
        "1",
        "--val-every-steps",
        "2",
        "--epochs",
        "1",
        "--device",
        "cpu",
    ]
    assert cli_main(ep_cli) == 0
    assert len(val_calls) == 1
    ep_hist = companion_history_path(ep_ckpt)
    ep_before = (ep_ckpt.stat().st_mtime_ns, ep_ckpt.read_bytes(), ep_hist.stat().st_mtime_ns, ep_hist.read_bytes())
    assert cli_main(ep_cli + ["--resume"]) == 0
    assert len(val_calls) == 1
    assert (ep_ckpt.stat().st_mtime_ns, ep_ckpt.read_bytes(), ep_hist.stat().st_mtime_ns, ep_hist.read_bytes()) == ep_before


@pytest.mark.ddp
def test_psfr_cross_gpu_effective_batch_invariant_mid_epoch_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os
    import signal
    import socket
    import torch.multiprocessing as mp
    from ultimate_project.cli import parse_args
    from ultimate_project.training import (
        companion_history_path,
        psfr_runners,
        run_psfr_pretrain,
        run_psfr_train,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for cross-GPU mid-epoch resume tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(8):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"xg_exp_{i}", pupil, seed=1500 + i, run_id=f"xg_run_{i}", with_probe=False
        )
    train_csv = tmp_path / "train.csv"
    train_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"xg_exp_{i},11.0" for i in range(8)]) + "\n",
        encoding="utf-8",
    )

    _require_loopback_tcp_port()  # skip in < 0.1 s when loopback TCP connect is blocked

    def _free_port() -> int:
        return _require_loopback_tcp_port()

    # 1. Supervised psfr train: uninterrupted 1-rank (GA=4, 2 steps) vs 1-rank (GA=4, step 1) -> 2-rank DDP (GA=2, step 2).
    sup_ref_ckpt = tmp_path / "sup_ref.pt"
    sup_split_ckpt = tmp_path / "sup_split.pt"
    sup_common: dict[str, object] = dict(
        manifest=train_csv,
        val_manifest=None,
        probe_exposure=None,
        no_probes=True,
        tb_logdir=None,
        pretrained_encoder=None,
        branch_from=None,
        encoder_attention="interleaved",
        command_mode="real",
        psf_use_commands=True,
        cadence_s=0.002,
        command_delay_steps=1,
        telemetry_source=[],
        dim=16,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        num_registers=4,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=2,
        encoder_lr_scale=0.3,
        freeze_encoder_epochs=0,
        phase_weight=1.0,
        shape_weight=1.0,
        flux_weight=1.0,
        psf_shape_loss="hellinger",
        consistency_weight=0.0,
        val_queries="4",
        query_chunk=16,
        epochs=1,
        lr=5e-5,
        beta1=0.9,
        muon_momentum=0.95,
        weight_decay=0.05,
        clip_grad=1.0,
        schedule="wsd",
        warmup_fraction=0.0,
        cooldown_fraction=0.0,
        min_lr_ratio=0.1,
        seed=29,
        num_workers=0,
        val_windows_per_obs=None,
        save_every_steps=1,
        val_every_steps=0,
        max_steps=2,
        device="cpu",
    )

    # Uninterrupted 1-rank reference (grad_accum=4 -> effective_batch=4, 2 updates).
    from types import SimpleNamespace

    run_psfr_train(SimpleNamespace(**sup_common, checkpoint=sup_ref_ckpt, grad_accum=4, resume=False))
    sup_ref = torch.load(sup_ref_ckpt, map_location="cpu", weights_only=True)
    assert sup_ref["global_step"] == 2
    assert sup_ref["epoch"] == 1
    assert sup_ref["window_cursor"] == 0

    # Split run step 0 -> 1 on 1 rank (grad_accum=4), interrupted via SIGUSR1 right after step 0.
    orig_clip = psfr_runners.clip_psfr_grad_norms
    clip_calls = 0

    def _sigusr1_after_first(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        nonlocal clip_calls
        clip_calls += 1
        if clip_calls == 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_clip(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", _sigusr1_after_first)
    run_psfr_train(SimpleNamespace(**sup_common, checkpoint=sup_split_ckpt, grad_accum=4, resume=False))
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", orig_clip)

    sup_mid = torch.load(sup_split_ckpt, map_location="cpu", weights_only=True)
    assert sup_mid["global_step"] == 1
    assert sup_mid["epoch"] == 0
    assert sup_mid["window_cursor"] == 4
    assert sup_mid["schedule"]["effective_batch"] == 4
    assert sup_mid["schedule"]["updates_per_epoch"] == 2

    # Mismatched effective_batch (1 rank with grad_accum=2 -> effective_batch=2 != 4) MUST raise ValueError!
    with pytest.raises(ValueError, match="schedule|effective_batch|world_size"):
        run_psfr_train(SimpleNamespace(**sup_common, checkpoint=sup_split_ckpt, grad_accum=2, resume=True))

    # Non-divisible window_cursor (3 % saved_ga=4 != 0) MUST raise ValueError!
    bad_cursor_ckpt = tmp_path / "sup_bad_cursor.pt"
    bad_state = dict(sup_mid)
    bad_state["window_cursor"] = 3
    torch.save(bad_state, bad_cursor_ckpt)
    with pytest.raises(ValueError, match="window_cursor"):
        run_psfr_train(SimpleNamespace(**sup_common, checkpoint=bad_cursor_ckpt, grad_accum=4, resume=True))

    # Resume step 1 -> 2 across 2-rank gloo DDP with grad_accum=2 (effective_batch=4, rescaled cursor 4 -> 2)!
    ddp_sup_args = dict(sup_common, checkpoint=sup_split_ckpt, grad_accum=2, resume=True)
    mp.spawn(_ddp_supervised_train_worker, args=(2, _free_port(), ddp_sup_args), nprocs=2, join=True)

    sup_resumed = torch.load(sup_split_ckpt, map_location="cpu", weights_only=True)
    assert sup_resumed["global_step"] == 2
    assert sup_resumed["epoch"] == 1
    assert sup_resumed["window_cursor"] == 0
    assert sup_resumed["schedule"]["effective_batch"] == 4
    assert sup_resumed["schedule"]["grad_accum"] == 2
    for key, ref_t in sup_ref["model"].items():
        torch.testing.assert_close(sup_resumed["model"][key], ref_t, rtol=1e-5, atol=1e-6)
    max_sup_update = max(
        float((sup_resumed["model"][k] - sup_mid["model"][k]).abs().max().item())
        for k in sup_ref["model"]
        if sup_ref["model"][k].is_floating_point()
    )
    assert max_sup_update > 1e-5

    sup_hist = [
        json.loads(line)
        for line in companion_history_path(sup_split_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [int(r["global_step"]) for r in sup_hist] == [0, 1]
    assert sup_hist[-1].get("epoch_end") is True

    # 2. MultiMAE psfr pretrain: uninterrupted 1-rank (GA=4, 2 steps) vs 1-rank (GA=4, step 1) -> 2-rank DDP (GA=2, step 2).
    pre_ref_ckpt = tmp_path / "pre_ref.pt"
    pre_split_ckpt = tmp_path / "pre_split.pt"
    pre_common: dict[str, object] = dict(
        manifest=train_csv,
        val_manifest=None,
        probe_exposure=None,
        no_probes=True,
        tb_logdir=None,
        encoder_attention="interleaved",
        max_wind_mps=None,
        subaperture_pitch_m=0.24757,
        cadence_s=0.002,
        command_delay_steps=1,
        mask_fraction=0.75,
        source_dropout=0.15,
        telemetry_source=[],
        max_targets=4,
        dim=16,
        heads=2,
        encoder_pairs=1,
        num_registers=4,
        frame_chunk=2,
        epochs=1,
        lr=5e-5,
        beta1=0.9,
        muon_momentum=0.95,
        weight_decay=0.05,
        clip_grad=1.0,
        schedule="wsd",
        warmup_fraction=0.0,
        cooldown_fraction=0.0,
        min_lr_ratio=0.1,
        seed=31,
        num_workers=0,
        val_windows_per_obs=None,
        save_every_steps=1,
        val_every_steps=0,
        max_steps=2,
        device="cpu",
    )

    run_psfr_pretrain(SimpleNamespace(**pre_common, checkpoint=pre_ref_ckpt, grad_accum=4, resume=False))
    pre_ref = torch.load(pre_ref_ckpt, map_location="cpu", weights_only=True)
    assert pre_ref["global_step"] == 2

    clip_calls = 0
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", _sigusr1_after_first)
    run_psfr_pretrain(SimpleNamespace(**pre_common, checkpoint=pre_split_ckpt, grad_accum=4, resume=False))
    monkeypatch.setattr(psfr_runners, "clip_psfr_grad_norms", orig_clip)

    pre_mid = torch.load(pre_split_ckpt, map_location="cpu", weights_only=True)
    assert pre_mid["global_step"] == 1
    assert pre_mid["window_cursor"] == 4

    with pytest.raises(ValueError, match="schedule|effective_batch|world_size"):
        run_psfr_pretrain(SimpleNamespace(**pre_common, checkpoint=pre_split_ckpt, grad_accum=2, resume=True))

    ddp_pre_args = dict(pre_common, checkpoint=pre_split_ckpt, grad_accum=2, resume=True)
    mp.spawn(_ddp_pretrain_worker, args=(2, _free_port(), ddp_pre_args), nprocs=2, join=True)

    pre_resumed = torch.load(pre_split_ckpt, map_location="cpu", weights_only=True)
    assert pre_resumed["global_step"] == 2
    assert pre_resumed["epoch"] == 1
    assert pre_resumed["window_cursor"] == 0
    for key, ref_t in pre_ref["pretrainer"].items():
        torch.testing.assert_close(pre_resumed["pretrainer"][key], ref_t, rtol=1e-5, atol=1e-6)
    max_pre_update = max(
        float((pre_resumed["pretrainer"][k] - pre_mid["pretrainer"][k]).abs().max().item())
        for k in pre_ref["pretrainer"]
        if pre_ref["pretrainer"][k].is_floating_point()
    )
    assert max_pre_update > 1e-5


@pytest.mark.parametrize("device", _available_devices())
def test_supervised_bf16_sdpa_inference_and_physical_invariants(
    tmp_path: Path, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager
    import shutil
    from types import SimpleNamespace
    import numpy as np
    from ultimate_project.evaluation import (
        compute_stamp_wing_and_mtf_metrics,
        psfr_eval,
        run_psfr_eval,
    )
    from ultimate_project.models.psfr import FieldPSFDecoder, PSFReconstructionTransformer
    from ultimate_project.optics.propagation import integrated_on_axis_psf
    from ultimate_project.training import (
        build_exposure_optimizers,
        psfr_runners,
        psfr_telemetry,
        run_psfr_train,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for supervised BF16 inference test")

    dev = torch.device(device)
    expected_bf16 = dev.type == "mps" or (dev.type == "cuda" and torch.cuda.is_bf16_supported())

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    train_dir = tmp_path / "bf16_tr_0"
    val_dir = tmp_path / "bf16_va_0"
    _write_mini_supervised_specula_exposure(
        train_dir, pupil, seed=1600, run_id="bf16_tr_run", with_probe=False
    )
    _write_mini_supervised_specula_exposure(
        val_dir, pupil, seed=1601, run_id="bf16_va_run", with_probe=False
    )

    # Second validation copy with arbitrary per-frame piston offsets on pupil > 0 for piston-invariance audit.
    val_piston_dir = tmp_path / "bf16_va_piston"
    shutil.copytree(val_dir, val_piston_dir)
    orig_phase = np.load(val_piston_dir / "residual_phase.npy").copy()
    piston_offsets = np.linspace(-2.3, 1.9, orig_phase.shape[0], dtype=np.float32)
    illum_mask = pupil.numpy() > 0
    for t_i, delta_c in enumerate(piston_offsets.tolist()):
        orig_phase[t_i, illum_mask] += delta_c
    np.save(val_piston_dir / "residual_phase.npy", orig_phase)

    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    val_piston_csv = tmp_path / "val_piston.csv"
    train_csv.write_text("exposure_dir\nbf16_tr_0\n", encoding="utf-8")
    val_csv.write_text("exposure_dir\nbf16_va_0\n", encoding="utf-8")
    val_piston_csv.write_text("exposure_dir\nbf16_va_piston\n", encoding="utf-8")

    # 1. Train 2 steps with mid-epoch validation (--val-every-steps 1) + WSD probes to verify
    #    @torch.inference_mode() -> base_model.train() -> backward() -> optimizer.step() transitions cleanly!
    ckpt = tmp_path / f"bf16_sup_{device}.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=val_csv,
            checkpoint=ckpt,
            no_probes=False,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            val_queries="4",
            query_chunk=4,
            grad_accum=1,
            epochs=2,
            val_every_steps=1,
            max_steps=2,
            device=device,
            seed=41,
        )
    )
    assert ckpt.is_file()

    # Load trained model for direct spy audits across all 3 supervised inference paths.
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = ExposureConfig(**saved["settings"]["config"])
    model = PSFReconstructionTransformer(pupil.numpy(), cfg)
    model.load_state_dict(saved["model"], strict=True)
    model = model.to(dev).train()

    sdpa_depth = 0
    orig_sdpa = psfr_runners._sdpa_backend_context

    @contextmanager
    def _spy_sdpa(d: torch.device):
        nonlocal sdpa_depth
        sdpa_depth += 1
        try:
            with orig_sdpa(d):
                yield
        finally:
            sdpa_depth -= 1

    monkeypatch.setattr(psfr_runners, "_sdpa_backend_context", _spy_sdpa)

    call_log: list[tuple[str, bool, bool, bool, torch.dtype | None]] = []
    orig_encode = PSFReconstructionTransformer.encode
    orig_decode_phase = PSFReconstructionTransformer.decode_phase
    orig_psf_forward = FieldPSFDecoder.forward

    def _record_call(tag: str) -> None:
        ac_on = torch.is_autocast_enabled(dev.type)
        ac_dt = torch.get_autocast_dtype(dev.type) if ac_on else None
        call_log.append((tag, sdpa_depth > 0, torch.is_inference_mode_enabled(), ac_on, ac_dt))

    def _spy_encode(self, *c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        _record_call("encode")
        return orig_encode(self, *c_args, **c_kwargs)

    def _spy_decode_phase(self, *c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        _record_call("decode_phase")
        return orig_decode_phase(self, *c_args, **c_kwargs)

    def _spy_psf_forward(self, *c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        _record_call("psf_decoder")
        return orig_psf_forward(self, *c_args, **c_kwargs)

    monkeypatch.setattr(PSFReconstructionTransformer, "encode", _spy_encode)
    monkeypatch.setattr(PSFReconstructionTransformer, "decode_phase", _spy_decode_phase)
    monkeypatch.setattr(FieldPSFDecoder, "forward", _spy_psf_forward)

    loss_checks: list[tuple[bool, torch.dtype, torch.dtype]] = []
    orig_sup_losses = psfr_runners.supervised_losses

    def _spy_sup_losses(outputs, *c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        loss_checks.append(
            (
                torch.is_autocast_enabled(dev.type),
                outputs["phase_j_rad"].dtype,
                outputs["psf"].dtype,
            )
        )
        return orig_sup_losses(outputs, *c_args, **c_kwargs)

    monkeypatch.setattr(psfr_runners, "supervised_losses", _spy_sup_losses)

    gt_prop_autocast: list[bool] = []
    orig_gt_prop = psfr_eval.integrated_on_axis_psf

    def _spy_gt_prop(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        gt_prop_autocast.append(torch.is_autocast_enabled(dev.type))
        return orig_gt_prop(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_eval, "integrated_on_axis_psf", _spy_gt_prop)

    eval_batch_checks: list[tuple[bool, np.dtype, np.dtype, np.dtype]] = []
    orig_eval_batch = psfr_eval.evaluate_psf_stamp_batch

    def _spy_eval_batch(pred_stamps, *c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        res = orig_eval_batch(pred_stamps, *c_args, **c_kwargs)
        pred_dt = (
            pred_stamps.detach().cpu().numpy().dtype
            if torch.is_tensor(pred_stamps)
            else np.asarray(pred_stamps).dtype
        )
        eval_batch_checks.append(
            (
                torch.is_autocast_enabled(dev.type),
                pred_dt,
                np.asarray(res["hellinger"]).dtype,
                np.asarray(res["radial_dex_super_nyquist_wings"]).dtype,
            )
        )
        return res

    monkeypatch.setattr(psfr_eval, "evaluate_psf_stamp_batch", _spy_eval_batch)

    def _assert_bf16_calls(label: str) -> None:
        tags = {entry[0] for entry in call_log}
        assert {"encode", "decode_phase", "psf_decoder"} <= tags, f"{label}: missing calls {tags}"
        for tag, in_sdpa, in_inf, ac_on, ac_dt in call_log:
            assert in_sdpa, f"{label}:{tag} did not run inside _sdpa_backend_context"
            assert in_inf, f"{label}:{tag} did not run inside torch.inference_mode()"
            assert ac_on is expected_bf16, f"{label}:{tag} autocast={ac_on} != {expected_bf16}"
            if expected_bf16:
                assert ac_dt == torch.bfloat16, f"{label}:{tag} autocast dtype={ac_dt}"

    # 2. Path A: _evaluate_supervised_validation + target piston invariance + post-inference training backward.
    call_log.clear()
    loss_checks.clear()
    red_orig, v_ref_orig = psfr_runners._evaluate_supervised_validation(
        model,
        [val_dir],
        pupil.numpy(),
        [],
        cfg.modes,
        cadence_s=0.002,
        command_delay_steps=1,
        command_mode="real",
        phase_rms=float(saved["phase_rms"]),
        val_queries=4,
        query_chunk=4,
        device=dev,
        rank=0,
        world_size=1,
        distributed=False,
    )
    _assert_bf16_calls("_evaluate_supervised_validation")
    assert loss_checks == [(False, torch.float32, torch.float32)]
    assert model.training is True

    red_piston, v_ref_piston = psfr_runners._evaluate_supervised_validation(
        model,
        [val_piston_dir],
        pupil.numpy(),
        [],
        cfg.modes,
        cadence_s=0.002,
        command_delay_steps=1,
        command_mode="real",
        phase_rms=float(saved["phase_rms"]),
        val_queries=4,
        query_chunk=4,
        device=dev,
        rank=0,
        world_size=1,
        distributed=False,
    )
    assert v_ref_piston == pytest.approx(v_ref_orig, rel=0.0, abs=1e-6)
    assert (red_piston["phase"][0] / red_piston["phase"][1]) == pytest.approx(
        red_orig["phase"][0] / red_orig["phase"][1], rel=0.0, abs=1e-6
    )

    # 3. Path B: _capture_supervised_probe under BF16 SDPA autocast.
    call_log.clear()
    probe_payload = psfr_telemetry._capture_supervised_probe(
        model,
        val_dir,
        pupil.numpy(),
        [],
        cfg.modes,
        cadence_s=0.002,
        command_delay_steps=1,
        command_mode="real",
        step_idx=1,
        epoch_one_based=1,
        lr=2e-4,
        schedule_phase="stable",
        device=dev,
        query_chunk=4,
    )
    _assert_bf16_calls("_capture_supervised_probe")
    assert model.training is True
    assert math.isfinite(float(probe_payload["phase_rms_rad"]))
    assert math.isfinite(float(probe_payload["hellinger_j"]))

    # Verify a live training forward + backward + optimizer step right after @torch.inference_mode() validation & probe!
    muon, adamw = build_exposure_optimizers(model, lr=1e-4)
    frames, commands, telemetry = psfr_telemetry._load_exposure_inputs(
        train_dir, pupil.numpy(), [], cfg.modes, 0.002, 1, dev
    )
    target_phase, queries, target_stamps = psfr_runners.exposure_phase_and_psf_queries(
        train_dir, pupil.numpy(), mode="val", num_fields=4, device=dev, frames_expected=frames.shape[1]
    )
    muon.zero_grad(set_to_none=True)
    adamw.zero_grad(set_to_none=True)
    with orig_sdpa(dev), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=expected_bf16):
        out_train = model(frames, commands, queries, telemetry=telemetry)
    l_p, l_h, l_f = orig_sup_losses(
        out_train, target_phase, target_stamps, model.pupil, phase_rms=float(saved["phase_rms"])
    )
    (l_p + l_h + l_f).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    muon.step()
    adamw.step()

    # 4. Path C: run_psfr_eval under BF16 SDPA autocast with FP64 metric reductions, GT prop outside BF16,
    #    piston invariance, Parseval/unit-flux bounds, and u > D/lambda zero MTF!
    call_log.clear()
    gt_prop_autocast.clear()
    eval_batch_checks.clear()
    eval_out_orig = tmp_path / f"eval_orig_{device}"
    summary_orig = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=eval_out_orig,
            train_manifest=None,
            check_gt_propagation=True,
            save_predictions=True,
            query_chunk=4,
            frame_chunk=2,
            cadence_s=0.002,
            command_delay_steps=1,
            device=device,
        )
    )
    _assert_bf16_calls("run_psfr_eval")
    assert gt_prop_autocast == [False, False]  # J and K GT propagation strictly outside BF16 autocast!
    # First evaluate_psf_stamp_batch call is model PSF eval: outside autocast, float32 decoded stamps -> float64 metrics!
    assert eval_batch_checks[0] == (False, np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.float64))

    eval_out_piston = tmp_path / f"eval_piston_{device}"
    summary_piston = run_psfr_eval(
        SimpleNamespace(
            manifest=val_piston_csv,
            checkpoint=ckpt,
            output_dir=eval_out_piston,
            train_manifest=None,
            check_gt_propagation=False,
            save_predictions=False,
            query_chunk=4,
            frame_chunk=2,
            cadence_s=0.002,
            command_delay_steps=1,
            device=device,
        )
    )
    assert summary_piston["model"]["phase"]["phase_rms_rad"] == pytest.approx(
        summary_orig["model"]["phase"]["phase_rms_rad"], rel=0.0, abs=1e-6
    )

    # Verify float32 predictions, Parseval/unit-flux bounds, and 3-regime radial dex/Hellinger.
    pred_files = sorted((eval_out_orig / "predictions").glob("*.npz"))
    assert len(pred_files) == 1
    pred_npz = np.load(pred_files[0])
    assert pred_npz["phase_j_rad"].dtype == np.float32
    assert pred_npz["psf_j"].dtype == np.float32
    assert pred_npz["psf_k"].dtype == np.float32
    for band_key in ("psf_j", "psf_k"):
        stamps = pred_npz[band_key]
        assert np.isfinite(stamps).all()
        assert (stamps >= 0.0).all()
        sums = stamps.sum(axis=(-2, -1))
        assert (sums > 0.0).all() and (sums <= 1.0 + 1e-4).all()

    overall = summary_orig["model"]["psf"]["overall"]
    for key in (
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "hellinger_core",
        "hellinger_ao_control",
        "hellinger_super_nyquist_wings",
    ):
        assert math.isfinite(float(overall[key])) and float(overall[key]) >= 0.0
    assert (
        overall["hellinger_sq_core"]
        + overall["hellinger_sq_ao_control"]
        + overall["hellinger_sq_super_nyquist_wings"]
    ) == pytest.approx(overall["hellinger_sq"], rel=0.0, abs=1e-12)

    # Propagate BF16-decoded float32 phase through Fraunhofer optics on device -> Parseval unit flux & zero MTF for u > D/lambda!
    yy_p, xx_p = np.ogrid[-32:32, -32:32]
    circ_pupil = torch.tensor((xx_p * xx_p + yy_p * yy_p <= 32 * 32).astype(np.float32), device=dev)
    decoded_phase_sub = torch.from_numpy(pred_npz["phase_j_rad"][:, :64, :64]).unsqueeze(0).to(dev)
    prop_dtype = torch.float32 if dev.type == "mps" else torch.float64
    prop_cfg_full = ExposureConfig(frame_size=224, patch_grid=32, stamp=128, fft_size=128)
    psf_prop = integrated_on_axis_psf(
        decoded_phase_sub.to(prop_dtype),
        circ_pupil,
        torch.tensor([1250.0], device=dev, dtype=prop_dtype),
        prop_cfg_full,
    )[0]
    assert float(psf_prop.min().item()) >= 0.0
    assert float(psf_prop.sum().item()) == pytest.approx(1.0, rel=0.0, abs=1e-6)
    mtf_res = compute_stamp_wing_and_mtf_metrics(
        psf_prop,
        psf_prop,
        pixel_scale_mas=16.27262,
        pupil=circ_pupil,
        pupil_diameter_px=64,
        fft_size=128,
        patch_grid=32,
    )
    assert mtf_res["mtf_beyond_cutoff_pred"] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(
        mtf_res["mtf_pred_radial"][~mtf_res["geometry"].mtf_passband_mask],
        0.0,
        atol=1e-6,
    )


def _ddp_psfr_eval_tb_worker(
    rank: int,
    world_size: int,
    port: int,
    args_dict: dict[str, object],
    per_rank_tb_root: Path | None,
) -> None:
    import argparse
    import os
    from ultimate_project.evaluation import run_psfr_eval

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    local_args = dict(args_dict)
    if per_rank_tb_root is not None:
        local_args["tb_logdir"] = per_rank_tb_root / f"rank_{rank}"
    try:
        run_psfr_eval(argparse.Namespace(**local_args))
    finally:
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)


@pytest.mark.ddp
def test_psfr_eval_ddp_baseline_cache_and_tensorboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import socket
    import sys
    from types import SimpleNamespace
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import torch.multiprocessing as mp
    from ultimate_project.evaluation import psfr_eval, run_psfr_eval
    from ultimate_project.training import run_psfr_train
    from ultimate_project.training.psfr_telemetry import EVAL_WIDEFIELD_FIGURE_TAG

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for psfr eval DDP baseline cache and TB test")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(3):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"ev3_tr_{i}", pupil, seed=1700 + i, run_id=f"ev3_tr_run_{i}", with_probe=False
        )
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"ev3_va_{i}", pupil, seed=1750 + i, run_id=f"ev3_va_run_{i}", with_probe=False
        )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir"] + [f"ev3_tr_{i}" for i in range(3)]) + "\n", encoding="utf-8")
    val_csv.write_text("\n".join(["exposure_dir"] + [f"ev3_va_{i}" for i in range(2)]) + "\n", encoding="utf-8")

    ckpt = tmp_path / "ev3_sup.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=53,
        )
    )
    assert ckpt.is_file()

    # 1. Single-process psfr eval with --train-manifest, --baseline-cache, --tb-logdir, and --check-gt-propagation.
    figs_before = set(plt.get_fignums())
    out_1r = tmp_path / "eval_1r"
    cache_1r = tmp_path / "baseline_1r.npz"
    tb_1r = tmp_path / "tb_1r"
    summary_1r = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=train_csv,
            baseline_cache=cache_1r,
            tb_logdir=tb_1r,
            check_gt_propagation=True,
            save_predictions=False,
            query_chunk=8,
            frame_chunk=2,
            cadence_s=0.002,
            command_delay_steps=1,
            device="cpu",
        )
    )
    assert set(plt.get_fignums()) == figs_before
    assert cache_1r.is_file()
    assert summary_1r["baseline_cache"] == str(cache_1r.resolve())
    with np.load(cache_1r, allow_pickle=False) as c1:
        assert c1["mean_psf_stamps"].dtype == np.float64
        assert int(c1["num_exposures"]) == 3
        stamps_1r = c1["mean_psf_stamps"].copy()

    ea_1r = EventAccumulator(str(tb_1r), size_guidance={"images": 0, "scalars": 0})
    ea_1r.Reload()
    scalar_tags_1r = set(ea_1r.Tags().get("scalars", []))
    image_tags_1r = set(ea_1r.Tags().get("images", []))
    assert EVAL_WIDEFIELD_FIGURE_TAG in image_tags_1r
    required_scalars = {
        "eval/phase/phase_rms_rad",
        "eval/phase/abs_piston_rad",
        "eval/phase/signed_piston_rad",
        "eval/psf/overall/hellinger",
        "eval/psf/j/radial_dex_super_nyquist_wings",
        "eval/psf/k/mtf_rel_error",
        "eval/psf/j/wing_ellipticity_error",
        "eval/outer_field/j/hellinger_super_nyquist_wings",
        "eval/outer_field/k/radial_dex_super_nyquist_wings",
        "eval/baseline/psf/overall/hellinger",
        "eval/baseline/psf/j/radial_dex_super_nyquist_wings",
        "eval/baseline/outer_field/k/hellinger_super_nyquist_wings",
        "eval/gt_propagation/overall/hellinger",
        "eval/gt_propagation/j/mtf_rel_error",
        "eval/gt_propagation/k/flux_abs_error",
    }
    assert required_scalars <= scalar_tags_1r
    assert not any(tag.startswith("eval/polychromatic/") for tag in scalar_tags_1r)
    for tag in required_scalars:
        evs = ea_1r.Scalars(tag)
        assert len(evs) == 1
        assert int(evs[0].step) == 1  # matches checkpoint global_step == 1
        assert math.isfinite(float(evs[0].value))

    # 2. Two-rank gloo DDP psfr eval: exact rtol=1e-6/atol=1e-7 parity + rank-0-only TensorBoard output.
    out_2r = tmp_path / "eval_2r"
    cache_2r = tmp_path / "baseline_2r.npz"
    tb_2r_root = tmp_path / "tb_2r"
    port = _require_loopback_tcp_port()
    ddp_args: dict[str, object] = dict(
        manifest=val_csv,
        checkpoint=ckpt,
        output_dir=out_2r,
        train_manifest=train_csv,
        baseline_cache=cache_2r,
        check_gt_propagation=True,
        save_predictions=False,
        query_chunk=8,
        frame_chunk=2,
        cadence_s=0.002,
        command_delay_steps=1,
        device="cpu",
    )
    mp.spawn(_ddp_psfr_eval_tb_worker, args=(2, port, ddp_args, tb_2r_root), nprocs=2, join=True)

    summary_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    with np.load(cache_2r, allow_pickle=False) as c2:
        np.testing.assert_allclose(c2["mean_psf_stamps"], stamps_1r, rtol=1e-6, atol=1e-7)
    for sec_name in ("model", "baseline"):
        for k in (
            "hellinger",
            "hellinger_core",
            "hellinger_ao_control",
            "hellinger_super_nyquist_wings",
            "radial_dex_core",
            "radial_dex_ao_control",
            "radial_dex_super_nyquist_wings",
            "mtf_rel_error",
            "flux_abs_error",
            "centroid_error_mas",
            "wing_ellipticity_error",
            "strehl_pred",
            "strehl_true",
            "strehl_abs_error",
            "fwhm_pred_mas",
            "fwhm_true_mas",
            "fwhm_abs_error_mas",
        ):
            assert summary_2r[sec_name]["psf"]["overall"][k] == pytest.approx(
                summary_1r[sec_name]["psf"]["overall"][k], rel=1e-6, abs=1e-7
            )
    assert summary_2r["model"]["phase"]["phase_rms_rad"] == pytest.approx(
        summary_1r["model"]["phase"]["phase_rms_rad"], rel=1e-6, abs=1e-7
    )
    assert summary_2r["model"]["psf_head"] == summary_1r["model"]["psf_head"] == "pixel_softmax"
    assert "polychromatic_on_axis" not in summary_1r and "polychromatic_on_axis" not in summary_2r
    assert "polychromatic_on_axis" not in summary_1r["model"] and "polychromatic_on_axis" not in summary_2r["model"]
    assert (tb_2r_root / "rank_0").is_dir() and list((tb_2r_root / "rank_0").glob("events.out.tfevents.*"))
    assert not (tb_2r_root / "rank_1").exists()

    # 3. Cached second run reusing --baseline-cache WITHOUT --train-manifest (and zero train.csv rescan).
    accum_calls: list[int] = []
    orig_accum = psfr_eval.accumulate_mean_psf_baseline_shard

    def _spy_accum(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        accum_calls.append(1)
        return orig_accum(*c_args, **c_kwargs)

    monkeypatch.setattr(psfr_eval, "accumulate_mean_psf_baseline_shard", _spy_accum)
    out_cached = tmp_path / "eval_cached"
    summary_cached = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_cached,
            train_manifest=None,
            baseline_cache=cache_2r,
            tb_logdir=None,
            check_gt_propagation=False,
            save_predictions=False,
            query_chunk=8,
            frame_chunk=2,
            cadence_s=0.002,
            command_delay_steps=1,
            device="cpu",
        )
    )
    assert accum_calls == []
    for k in ("hellinger", "radial_dex_super_nyquist_wings", "mtf_rel_error", "flux_abs_error"):
        assert summary_cached["baseline"]["psf"]["overall"][k] == pytest.approx(
            summary_1r["baseline"]["psf"]["overall"][k], rel=1e-6, abs=1e-7
        )

    # 4. Cache validation guards: missing cache without --train-manifest, pupil mismatch, field-catalog mismatch.
    with pytest.raises(ValueError, match="does not exist"):
        run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=ckpt,
                output_dir=tmp_path / "eval_missing_cache",
                train_manifest=None,
                baseline_cache=tmp_path / "no_such_cache.npz",
                device="cpu",
            )
        )

    bad_pupil_cache = tmp_path / "bad_pupil_cache.npz"
    with np.load(cache_2r, allow_pickle=False) as c2:
        bad_p = c2["pupil"].copy()
        bad_p[0, 0] = 0.0
        np.savez_compressed(
            bad_pupil_cache,
            mean_psf_stamps=c2["mean_psf_stamps"],
            field_ids=c2["field_ids"],
            field_xy=c2["field_xy"],
            pupil=bad_p,
            num_exposures=c2["num_exposures"],
        )
    with pytest.raises(ValueError, match="pupil"):
        run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=ckpt,
                output_dir=tmp_path / "eval_bad_pupil",
                train_manifest=None,
                baseline_cache=bad_pupil_cache,
                device="cpu",
            )
        )

    bad_fields_cache = tmp_path / "bad_fields_cache.npz"
    with np.load(cache_2r, allow_pickle=False) as c2:
        bad_xy = c2["field_xy"].copy()
        bad_xy[0, 0] += 0.5
        np.savez_compressed(
            bad_fields_cache,
            mean_psf_stamps=c2["mean_psf_stamps"],
            field_ids=c2["field_ids"],
            field_xy=bad_xy,
            pupil=c2["pupil"],
            num_exposures=c2["num_exposures"],
        )
    with pytest.raises(ValueError, match="field catalog"):
        run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=ckpt,
                output_dir=tmp_path / "eval_bad_fields",
                train_manifest=None,
                baseline_cache=bad_fields_cache,
                device="cpu",
            )
        )

    # 5. Standalone GT-propagation-only TensorBoard figure & fail-fast ImportError when tensorboard is blocked.
    tb_gt = tmp_path / "tb_gt_only"
    run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=None,
            output_dir=tmp_path / "eval_gt_only",
            train_manifest=None,
            baseline_cache=None,
            tb_logdir=tb_gt,
            check_gt_propagation=True,
            save_predictions=False,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )
    ea_gt = EventAccumulator(str(tb_gt), size_guidance={"images": 0, "scalars": 0})
    ea_gt.Reload()
    assert EVAL_WIDEFIELD_FIGURE_TAG in set(ea_gt.Tags().get("images", []))
    assert "eval/gt_propagation/overall/hellinger" in set(ea_gt.Tags().get("scalars", []))

    monkeypatch.setitem(sys.modules, "tensorboard", None)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    with pytest.raises(ImportError):
        run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=None,
                output_dir=tmp_path / "eval_blocked_tb",
                tb_logdir=tmp_path / "blocked_tb_dir",
                check_gt_propagation=True,
                device="cpu",
            )
        )
    # Without --tb-logdir, psfr eval succeeds cleanly even with tensorboard blocked!
    gt_no_tb = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=None,
            output_dir=tmp_path / "eval_no_tb_ok",
            tb_logdir=None,
            check_gt_propagation=True,
            device="cpu",
        )
    )
    assert math.isfinite(float(gt_no_tb["gt_propagation"]["overall"]["hellinger"]))


def test_veran_otf_train_transfer_resume_branch_legacy_compat_and_polychromatic_eval(
    tmp_path: Path,
) -> None:
    """Verify --psf-head veran_otf transfer/resume/branch, legacy fallback & mismatch guards, and polychromatic J/H/Ks + custom filter eval."""
    import json
    from types import SimpleNamespace
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.evaluation.psfr_eval import _summarize_polychromatic_on_axis, load_filter_curve, run_psfr_eval
    from ultimate_project.training import run_psfr_pretrain, run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for veran_otf end-to-end training & eval test")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"vo_tr_{i}", pupil, seed=3100 + i, run_id=f"vo_tr_run_{i}", with_probe=False
        )
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"vo_va_{i}", pupil, seed=3200 + i, run_id=f"vo_va_run_{i}", with_probe=False
        )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir", "vo_tr_0", "vo_tr_1"]) + "\n", encoding="utf-8")
    val_csv.write_text("\n".join(["exposure_dir", "vo_va_0", "vo_va_1"]) + "\n", encoding="utf-8")

    # 1. Stage-1 MultiMAE pretrain checkpoint transfers cleanly into Stage-2 --psf-head veran_otf.
    from ultimate_project.cli import parse_args

    pre_ckpt = tmp_path / "pretrain_enc.pt"
    run_psfr_pretrain(
        parse_args(
            [
                "psfr",
                "pretrain",
                str(train_csv),
                "--checkpoint",
                str(pre_ckpt),
                "--no-probes",
                "--subaperture-pitch-m",
                "0.25",
                "--max-wind-mps",
                "10.0",
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "1",
                "--device",
                "cpu",
                "--seed",
                "11",
            ]
        )
    )
    assert pre_ckpt.is_file()

    veran_ckpt = tmp_path / "sup_veran.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=val_csv,
            pretrained_encoder=pre_ckpt,
            checkpoint=veran_ckpt,
            no_probes=True,
            psf_head="veran_otf",
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            save_every_steps=1,
            device="cpu",
            seed=13,
        )
    )
    assert veran_ckpt.is_file()
    saved_veran = torch.load(veran_ckpt, map_location="cpu", weights_only=True)
    assert saved_veran["settings"]["config"]["psf_head"] == "veran_otf"

    # 2. --resume and --branch-from succeed when psf_head matches, and raise ValueError on mismatch.
    with pytest.raises(ValueError, match="differ"):
        run_psfr_train(
            SimpleNamespace(
                manifest=train_csv,
                val_manifest=val_csv,
                checkpoint=veran_ckpt,
                resume=True,
                no_probes=True,
                psf_head="pixel_softmax",
                dim=16,
                decoder_dim=16,
                heads=2,
                encoder_pairs=1,
                phase_depth=1,
                psf_depth=1,
                frame_chunk=2,
                grad_accum=1,
                max_steps=1,
                device="cpu",
                seed=13,
            )
        )

    # Matching --resume exits idempotently at max_steps=1
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=val_csv,
            checkpoint=veran_ckpt,
            resume=True,
            no_probes=True,
            psf_head="veran_otf",
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=13,
        )
    )

    # Mismatched --branch-from raises ValueError; matching --branch-from succeeds
    with pytest.raises(ValueError, match="differ"):
        run_psfr_train(
            SimpleNamespace(
                manifest=train_csv,
                val_manifest=val_csv,
                branch_from=veran_ckpt,
                checkpoint=tmp_path / "branch_bad.pt",
                no_probes=True,
                psf_head="pixel_softmax",
                dim=16,
                decoder_dim=16,
                heads=2,
                encoder_pairs=1,
                phase_depth=1,
                psf_depth=1,
                frame_chunk=2,
                grad_accum=1,
                max_steps=2,
                device="cpu",
                seed=13,
            )
        )

    branch_ok = tmp_path / "branch_veran.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=val_csv,
            branch_from=veran_ckpt,
            checkpoint=branch_ok,
            no_probes=True,
            psf_head="veran_otf",
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=2,
            device="cpu",
            seed=13,
        )
    )
    assert branch_ok.is_file()

    # 3. Legacy supervised checkpoint omitting psf_head/coherent_fourier_max_cycles/uncert_polar_rings
    #    restores cleanly as pixel_softmax under --resume, --branch-from, and psfr eval, and rejects veran_otf.
    pix_ckpt = tmp_path / "sup_pixel.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=val_csv,
            checkpoint=pix_ckpt,
            no_probes=True,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=17,
        )
    )
    legacy_ckpt = tmp_path / "sup_legacy.pt"
    legacy_state = torch.load(pix_ckpt, map_location="cpu", weights_only=True)
    for k in ("psf_head", "coherent_fourier_max_cycles", "zernike_max_order", "uncert_polar_rings"):
        legacy_state["settings"]["config"].pop(k, None)
    torch.save(legacy_state, legacy_ckpt)

    # Legacy checkpoint resumes cleanly under default pixel_softmax
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=val_csv,
            checkpoint=legacy_ckpt,
            resume=True,
            no_probes=True,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=17,
        )
    )
    # Legacy checkpoint rejects --psf-head veran_otf on --branch-from
    with pytest.raises(ValueError, match="differ"):
        run_psfr_train(
            SimpleNamespace(
                manifest=train_csv,
                val_manifest=val_csv,
                branch_from=legacy_ckpt,
                checkpoint=tmp_path / "legacy_branch_bad.pt",
                no_probes=True,
                psf_head="veran_otf",
                dim=16,
                decoder_dim=16,
                heads=2,
                encoder_pairs=1,
                phase_depth=1,
                psf_depth=1,
                frame_chunk=2,
                grad_accum=1,
                max_steps=2,
                device="cpu",
                seed=17,
            )
        )

    # 4. Custom .csv and .npz filter curves + zero-shot polychromatic J/H/Ks evaluation on BOTH veran_otf and legacy pixel_softmax
    custom_csv = tmp_path / "custom_yband.csv"
    custom_csv.write_text(
        "wavelength_nm,throughput\n950.0,0.0\n980.0,0.5\n1020.0,1.0\n1070.0,0.4\n1120.0,0.0\n",
        encoding="utf-8",
    )
    custom_npz = tmp_path / "custom_nb164.npz"
    np.savez(
        custom_npz,
        wavelengths_nm=np.array([1620.0, 1640.0, 1660.0], dtype=np.float64),
        throughput=np.array([0.3, 1.0, 0.3], dtype=np.float64),
    )

    for label, ckpt_path, expected_head in (
        ("veran", veran_ckpt, "veran_otf"),
        ("legacy_pix", legacy_ckpt, "pixel_softmax"),
    ):
        eval_dir = tmp_path / f"eval_{label}"
        tb_dir = tmp_path / f"tb_{label}"
        summary = run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=ckpt_path,
                output_dir=eval_dir,
                train_manifest=None,
                baseline_cache=None,
                tb_logdir=tb_dir,
                filter_curve=[custom_csv, custom_npz],
                check_gt_propagation=False,
                save_predictions=False,
                query_chunk=8,
                frame_chunk=2,
                device="cpu",
            )
        )
        assert summary["model"]["psf_head"] == expected_head
        # Both veran_otf and pixel_softmax report wide-field J/K strehl, fwhm_mas, and ee50_mas
        for bname in ("J", "K"):
            bsec = summary["model"]["psf"]["by_band"][bname]
            assert math.isfinite(bsec["strehl_pred"]) and bsec["strehl_pred"] > 0.0
            assert math.isfinite(bsec["fwhm_pred_mas"]) and bsec["fwhm_pred_mas"] > 0.0
            assert 0.0 <= bsec["ee50_valid_fraction"] <= 1.0
        if expected_head == "pixel_softmax":
            assert "polychromatic_on_axis" not in summary
            assert "polychromatic_on_axis" not in summary["model"]
            on_disk = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
            assert "polychromatic_on_axis" not in on_disk
            with np.load(eval_dir / "metrics.npz", allow_pickle=False) as mz:
                assert "polychromatic_filter_names" not in mz.files
                assert "model_strehl_pred" in mz.files and "model_fwhm_pred_mas" in mz.files
            continue

        poly = summary["polychromatic_on_axis"]
        assert poly == summary["model"]["polychromatic_on_axis"]
        assert poly["filters"] == ["IRCS_J", "IRCS_H", "IRCS_Kp", "custom_yband", "custom_nb164"]
        assert set(poly["by_filter"].keys()) == {"IRCS_J", "IRCS_H", "IRCS_Kp", "custom_yband", "custom_nb164"}
        assert math.isfinite(poly["overall"]["hellinger"])
        for fname in ("IRCS_J", "IRCS_H", "IRCS_Kp", "custom_yband", "custom_nb164"):
            fsec = poly["by_filter"][fname]
            assert fsec["count"] == 2
            assert len(fsec["wavelength_range_nm"]) == 2
            assert fsec["effective_wavelength_nm"] > 0.0
            assert fsec["pixel_scale_mas"] > 0.0
            assert fsec["num_wavelengths"] >= 1
            assert isinstance(fsec["by_campaign"], dict) and len(fsec["by_campaign"]) >= 1
            for mk in (
                "hellinger",
                "hellinger_super_nyquist_wings",
                "radial_dex_core",
                "radial_dex_ao_control",
                "radial_dex_super_nyquist_wings",
                "mtf_rel_error",
                "flux_abs_error",
                "centroid_error_mas",
            ):
                assert math.isfinite(fsec[mk])

        # Verify summary.json & metrics.npz polychromatic arrays
        on_disk = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
        assert on_disk["polychromatic_on_axis"]["filters"] == poly["filters"]
        with np.load(eval_dir / "metrics.npz", allow_pickle=False) as mz:
            assert list(mz["polychromatic_filter_names"].tolist()) == poly["filters"]
            assert mz["polychromatic_hellinger"].shape == (2, 5)
            assert mz["polychromatic_radial_dex_super_nyquist_wings"].shape == (2, 5)
            assert mz["polychromatic_mtf_rel_error"].shape == (2, 5)
            assert mz["polychromatic_radial_bin_centers_lam_d_by_filter"].shape[0] == 5
            assert mz["polychromatic_mtf_bin_centers_u_norm_by_filter"].shape[0] == 5
            assert mz["polychromatic_mtf_rel_error_curve_by_filter"].shape[0] == 5
            assert np.isfinite(mz["polychromatic_hellinger"]).all()

        # Verify rank-0 TensorBoard polychromatic scalars
        ea = EventAccumulator(str(tb_dir), size_guidance={"images": 0, "scalars": 0})
        ea.Reload()
        tb_tags = set(ea.Tags().get("scalars", []))
        for prefix in ("overall", "ircs_j", "ircs_h", "ircs_kp", "custom_yband", "custom_nb164"):
            for mk in (
                "hellinger",
                "hellinger_super_nyquist_wings",
                "radial_dex_core",
                "radial_dex_ao_control",
                "radial_dex_super_nyquist_wings",
                "mtf_rel_error",
                "flux_abs_error",
                "centroid_error_mas",
            ):
                tag = f"eval/polychromatic/{prefix}/{mk}"
                assert tag in tb_tags, f"Missing TB tag {tag}"
                evs = ea.Scalars(tag)
                assert len(evs) == 1 and math.isfinite(float(evs[0].value))

    # 5. Supervised psfr lr-range with --psf-head veran_otf & --pretrained-encoder
    from ultimate_project.training.psfr_sweep import run_psfr_lr_range

    lr_dir = tmp_path / "lr_veran"
    run_psfr_lr_range(
        parse_args(
            [
                "psfr",
                "lr-range",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--objective",
                "supervised",
                "--psf-head",
                "veran_otf",
                "--pretrained-encoder",
                str(pre_ckpt),
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--lr-test-steps",
                "2",
                "--outdir",
                str(lr_dir),
                "--device",
                "cpu",
            ]
        )
    )
    assert (lr_dir / "psfr_lr_range.csv").is_file()

    # Invalid filter curves fail loudly (missing file and unsupported extension)
    with pytest.raises(ValueError, match="does not exist"):
        load_filter_curve(tmp_path / "missing_curve.csv")
    bad_ext = tmp_path / "bad_curve.txt"
    bad_ext.write_text("1250.0,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_filter_curve(bad_ext)


@pytest.mark.ddp
def test_psfr_eval_polychromatic_veran_otf_two_rank_gloo_ddp_parity(tmp_path: Path) -> None:
    """1-rank vs 2-rank gloo DDP parity (rtol=1e-6, atol=1e-7) for veran_otf polychromatic J/H/Ks + custom filter eval."""
    import json
    import socket
    from types import SimpleNamespace
    import numpy as np
    import torch.multiprocessing as mp
    from ultimate_project.evaluation import run_psfr_eval
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for veran_otf DDP eval parity test")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"vd_tr_{i}", pupil, seed=3400 + i, run_id=f"vd_tr_run_{i}", with_probe=False
        )
        _write_mini_supervised_specula_exposure(
            tmp_path / f"vd_va_{i}", pupil, seed=3500 + i, run_id=f"vd_va_run_{i}", with_probe=False
        )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir", "vd_tr_0", "vd_tr_1"]) + "\n", encoding="utf-8")
    val_csv.write_text("\n".join(["exposure_dir", "vd_va_0", "vd_va_1"]) + "\n", encoding="utf-8")

    ckpt = tmp_path / "veran_ddp.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="veran_otf",
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=29,
        )
    )
    custom_csv = tmp_path / "ddp_filter.csv"
    custom_csv.write_text("wavelength_nm,throughput\n1550.0,0.4\n1620.0,1.0\n1700.0,0.5\n", encoding="utf-8")

    out_1r = tmp_path / "eval_veran_1r"
    tb_1r = tmp_path / "tb_veran_1r"
    summary_1r = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=None,
            baseline_cache=None,
            tb_logdir=tb_1r,
            filter_curve=[custom_csv],
            check_gt_propagation=False,
            save_predictions=False,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )

    out_2r = tmp_path / "eval_veran_2r"
    tb_2r_root = tmp_path / "tb_veran_2r"
    port = _require_loopback_tcp_port()
    ddp_args: dict[str, object] = dict(
        manifest=val_csv,
        checkpoint=ckpt,
        output_dir=out_2r,
        train_manifest=None,
        baseline_cache=None,
        filter_curve=[custom_csv],
        check_gt_propagation=False,
        save_predictions=False,
        query_chunk=8,
        frame_chunk=2,
        device="cpu",
    )
    mp.spawn(_ddp_psfr_eval_tb_worker, args=(2, port, ddp_args, tb_2r_root), nprocs=2, join=True)

    summary_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    assert summary_2r["model"]["psf_head"] == "veran_otf"
    for fname in ("IRCS_J", "IRCS_H", "IRCS_Kp", "ddp_filter"):
        for pk in (
            "hellinger",
            "hellinger_super_nyquist_wings",
            "radial_dex_core",
            "radial_dex_ao_control",
            "radial_dex_super_nyquist_wings",
            "mtf_rel_error",
            "flux_abs_error",
            "centroid_error_mas",
        ):
            assert summary_2r["polychromatic_on_axis"]["by_filter"][fname][pk] == pytest.approx(
                summary_1r["polychromatic_on_axis"]["by_filter"][fname][pk], rel=1e-6, abs=1e-7
            )
    assert (tb_2r_root / "rank_0").is_dir() and list((tb_2r_root / "rank_0").glob("events.out.tfevents.*"))
    assert not (tb_2r_root / "rank_1").exists()


def test_bregman_shape_losses_unbiased_mean_and_flux_isolation() -> None:
    """sg_chi2 & poisson_kl recover unbiased E[I_w] across 6 decades with exact flux_logit isolation."""
    from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

    # 1. Construct a stochastic 2-state PSF ensemble with high halo variance around a common core.
    #    Under Hellinger, E[sqrt(q)] < sqrt(E[q]) shrinks the optimal predicted halo downward,
    #    whereas both sg_chi2 and poisson_kl have exact stationary point p* = E[q]!
    s = 16
    yy, xx = torch.meshgrid(torch.arange(s, dtype=torch.float64) - 8.0, torch.arange(s, dtype=torch.float64) - 8.0, indexing="ij")
    r2 = yy.square() + xx.square()
    core = torch.exp(-r2 / 2.0)
    halo_a = 1e-2 * torch.exp(-((yy - 4.0).square() + (xx + 3.0).square()) / 4.0)
    halo_b = 1e-2 * torch.exp(-((yy + 4.0).square() + (xx - 3.0).square()) / 4.0)
    # Include a 6-decade floor pixel (~1e-6 relative to peak)
    q_a = core + halo_a + 1e-6
    q_b = core + halo_b + 1e-6
    q_a = q_a / q_a.sum()
    q_b = q_b / q_b.sum()
    q_ens = torch.stack([q_a, q_b], dim=0).unsqueeze(1).float()  # [2, 1, 16, 16]
    q_mean = q_ens.mean(dim=0, keepdim=True)  # [1, 1, 16, 16]

    # Stationary-point gradient check at pred == E[q]
    for loss_name in ("sg_chi2", "poisson_kl"):
        p_star = q_mean.expand_as(q_ens).clone().detach().requires_grad_(True)
        shape_l, _ = psf_hellinger_flux_losses(p_star, q_ens, shape_loss=loss_name)
        shape_l.backward()
        assert p_star.grad is not None and torch.isfinite(p_star.grad).all()
        # Mean gradient across the 2 stochastic targets vanishes identically at p* = E[q]!
        assert float(p_star.grad.sum(dim=0).abs().max().item()) < 1e-6

    # Contrast with Hellinger: nonzero gradient at p* = E[q] because E[sqrt(q)] < sqrt(E[q])
    p_hell = q_mean.expand_as(q_ens).clone().detach().requires_grad_(True)
    hell_l, _ = psf_hellinger_flux_losses(p_hell, q_ens, shape_loss="hellinger")
    hell_l.backward()
    assert p_hell.grad is not None
    assert float(p_hell.grad.sum(dim=0).abs().max().item()) > 1e-4

    # 2. Direct optimization recovery of E[q] on stochastic halo pixels
    halo_mask = (halo_a + halo_b) > 2e-3
    recovered: dict[str, torch.Tensor] = {}
    for loss_name in ("sg_chi2", "poisson_kl", "hellinger"):
        logits = torch.log(q_mean[0, 0].clamp_min(1e-7)).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            pred = torch.softmax(logits.reshape(-1), dim=0).reshape(1, 1, s, s).expand_as(q_ens)
            l_shape, _ = psf_hellinger_flux_losses(pred, q_ens, shape_loss=loss_name)
            l_shape.backward()
            opt.step()
        with torch.no_grad():
            recovered[loss_name] = torch.softmax(logits.reshape(-1), dim=0).reshape(s, s)

    target_halo_sum = float(q_mean[0, 0][halo_mask].sum().item())
    sg_halo_sum = float(recovered["sg_chi2"][halo_mask].sum().item())
    pk_halo_sum = float(recovered["poisson_kl"][halo_mask].sum().item())
    he_halo_sum = float(recovered["hellinger"][halo_mask].sum().item())
    assert abs(sg_halo_sum - target_halo_sum) / target_halo_sum < 1e-3
    assert abs(pk_halo_sum - target_halo_sum) / target_halo_sum < 1e-3
    # Hellinger systematically underestimates high-variance halo flux!
    assert he_halo_sum < target_halo_sum * 0.92

    # 3. Finite non-zero gradients across 6 orders of magnitude and exact radial flux_logit isolation
    target_6dec = q_mean.clone()
    assert float((target_6dec.max() / target_6dec.min()).item()) > 1e4
    pert = (0.3 * (yy / 8.0) - 0.15 * (xx / 8.0) + 0.1).float().unsqueeze(0).unsqueeze(0)
    for loss_name in ("sg_chi2", "poisson_kl"):
        shape_logits = (torch.log(target_6dec.clamp_min(1e-7)) + pert).detach().requires_grad_(True)
        flux_logit = torch.tensor(0.3, dtype=torch.float32, requires_grad=True)
        pred_shape_unit = torch.softmax(shape_logits.reshape(1, 1, -1), dim=-1).reshape_as(target_6dec)
        pred_scaled = pred_shape_unit * torch.sigmoid(flux_logit)
        l_shape, l_flux = psf_hellinger_flux_losses(pred_scaled, target_6dec, shape_loss=loss_name)
        g_shape_logits, g_flux_from_shape = torch.autograd.grad(
            l_shape, (shape_logits, flux_logit), retain_graph=True
        )
        assert torch.isfinite(g_shape_logits).all()
        assert float(g_shape_logits.abs().min().item()) > 0.0
        assert abs(float(g_flux_from_shape.item())) < 1e-7
        (g_flux_from_flux,) = torch.autograd.grad(l_flux, (flux_logit,))
        assert abs(float(g_flux_from_flux.item())) > 1e-4


def test_veran_parity_regularizers_zero_extra_pass_and_ckpt_inheritance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify parity degeneracy breaking, 0 extra decode_field_latents calls, and CLI checkpoint inheritance."""
    import json
    from ultimate_project.cli import parse_args
    from ultimate_project.models.psfr import VeranFieldPSFDecoder
    from ultimate_project.training import run_psfr_train
    from ultimate_project.training.psfr_losses import veran_parity_regularizers

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for veran parity regularizer training test")

    # 1. Direct mathematical check: phase anchor breaks +phi_even vs -phi_even centrosymmetric degeneracy
    #    and fov_smooth penalizes FoV sign flips between adjacent field points.
    pupil_small = torch.zeros(32, 32, dtype=torch.float32)
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, 32), torch.linspace(-1.0, 1.0, 32), indexing="ij")
    r2 = yy.square() + xx.square()
    pupil_small[r2 <= 0.85**2] = 1.0
    # Defocus (2*r^2 - 1), demeaned on illuminated pupil, is centrosymmetric even:
    # +phi_even and -phi_even produce identical on-axis PSF!
    phi_raw = (2.0 * r2 - 1.0) * pupil_small
    illum_mask = pupil_small > 0
    phi_raw = torch.where(illum_mask, phi_raw - phi_raw[illum_mask].mean(), torch.zeros_like(phi_raw))
    phi_even = phi_raw.unsqueeze(0).unsqueeze(0).expand(1, 4, 32, 32).clone()
    aux_pos = {
        "on_axis_phase": phi_even,
        "on_axis_batch_idx": torch.tensor([0], dtype=torch.long),
        "unique_xy": torch.tensor([[[0.0, 0.0], [1.0, 0.0]]], dtype=torch.float32),
        "z_coeffs": torch.ones((1, 2, 4, 6), dtype=torch.float32),
        "fourier_modes": torch.ones((1, 2, 4, 8), dtype=torch.float32),
    }
    aux_neg_anchor = {**aux_pos, "on_axis_phase": -phi_even}
    z_flip = torch.ones((1, 2, 4, 6), dtype=torch.float32)
    z_flip[:, 1] = -1.0
    f_flip = torch.ones((1, 2, 4, 8), dtype=torch.float32)
    f_flip[:, 1] = -1.0
    aux_fov_flip = {**aux_pos, "z_coeffs": z_flip, "fourier_modes": f_flip}

    l_anc_pos, l_fov_same = veran_parity_regularizers(aux_pos, phi_even, pupil_small, phase_rms=1.0)
    l_anc_neg, _ = veran_parity_regularizers(aux_neg_anchor, phi_even, pupil_small, phase_rms=1.0)
    _, l_fov_flip = veran_parity_regularizers(aux_fov_flip, phi_even, pupil_small, phase_rms=1.0)
    assert float(l_anc_pos.item()) < 1e-10
    assert float(l_anc_neg.item()) > 0.1
    assert float(l_fov_same.item()) < 1e-10
    assert float(l_fov_flip.item()) > 1.0

    # 2. End-to-end psfr train with parity regularizers: 0 extra decode_field_latents calls!
    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"vp_tr_{i}", pupil, seed=4100 + i, run_id=f"vp_tr_{i}", with_probe=False
        )
        _write_mini_supervised_specula_exposure(
            tmp_path / f"vp_va_{i}", pupil, seed=4200 + i, run_id=f"vp_va_{i}", with_probe=False
        )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir", "vp_tr_0", "vp_tr_1"]) + "\n", encoding="utf-8")
    val_csv.write_text("\n".join(["exposure_dir", "vp_va_0", "vp_va_1"]) + "\n", encoding="utf-8")

    decode_calls = 0
    forward_calls = 0
    orig_decode = VeranFieldPSFDecoder.decode_field_latents
    orig_fwd = VeranFieldPSFDecoder.forward

    def _spy_decode(self: VeranFieldPSFDecoder, *args: object, **kwargs: object) -> object:
        nonlocal decode_calls
        decode_calls += 1
        return orig_decode(self, *args, **kwargs)  # type: ignore[arg-type]

    def _spy_fwd(self: VeranFieldPSFDecoder, *args: object, **kwargs: object) -> object:
        nonlocal forward_calls
        forward_calls += 1
        return orig_fwd(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(VeranFieldPSFDecoder, "decode_field_latents", _spy_decode)
    monkeypatch.setattr(VeranFieldPSFDecoder, "forward", _spy_fwd)

    # First run baseline with parity weights == 0 to capture baseline checkpointed decode_field_latents count.
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(train_csv),
                "--checkpoint",
                str(tmp_path / "veran_no_parity.pt"),
                "--no-probes",
                "--psf-head",
                "veran_otf",
                "--shape-loss",
                "sg_chi2",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "2",
                "--save-every-steps",
                "2",
                "--device",
                "cpu",
                "--seed",
                "19",
            ]
        )
    )
    baseline_decode_calls = decode_calls
    baseline_forward_calls = forward_calls
    decode_calls = 0
    forward_calls = 0

    ckpt_path = tmp_path / "veran_parity.pt"
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(train_csv),
                "--checkpoint",
                str(ckpt_path),
                "--no-probes",
                "--psf-head",
                "veran_otf",
                "--shape-loss",
                "sg_chi2",
                "--veran-phase-anchor-weight",
                "0.1",
                "--veran-fov-smooth-weight",
                "0.05",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "2",
                "--save-every-steps",
                "2",
                "--device",
                "cpu",
                "--seed",
                "19",
            ]
        )
    )
    # Zero extra decode_field_latents or VeranFieldPSFDecoder.forward passes when parity regularizers are active!
    assert forward_calls == baseline_forward_calls == 2
    assert decode_calls == baseline_decode_calls, (
        f"Expected 0 extra decode_field_latents calls ({baseline_decode_calls}), got {decode_calls}"
    )

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert saved["settings"]["config"]["psf_head"] == "veran_otf"
    assert saved["settings"]["veran_phase_anchor_weight"] == pytest.approx(0.1)
    assert saved["settings"]["veran_fov_smooth_weight"] == pytest.approx(0.05)
    assert saved["settings"]["psf_shape_loss"] == "sg_chi2"

    hist_lines = [
        json.loads(line)
        for line in (tmp_path / "veran_parity.history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(hist_lines) == 2
    assert math.isfinite(hist_lines[0]["train_losses"]["veran_phase_anchor"])
    assert math.isfinite(hist_lines[0]["train_losses"]["veran_fov_smooth"])

    # 3. --resume and --branch-from via parse_args OMITTING --psf-head cleanly inherit psf_head="veran_otf"
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(train_csv),
                "--checkpoint",
                str(ckpt_path),
                "--resume",
                "--no-probes",
                "--shape-loss",
                "sg_chi2",
                "--veran-phase-anchor-weight",
                "0.1",
                "--veran-fov-smooth-weight",
                "0.05",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "2",
                "--device",
                "cpu",
                "--seed",
                "19",
            ]
        )
    )

    branch_ckpt = tmp_path / "veran_branch_inherit.pt"
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(train_csv),
                "--branch-from",
                str(ckpt_path),
                "--checkpoint",
                str(branch_ckpt),
                "--no-probes",
                "--shape-loss",
                "poisson_kl",
                "--veran-phase-anchor-weight",
                "0.0",
                "--veran-fov-smooth-weight",
                "0.0",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "3",
                "--device",
                "cpu",
                "--seed",
                "19",
            ]
        )
    )
    saved_branch = torch.load(branch_ckpt, map_location="cpu", weights_only=True)
    assert saved_branch["settings"]["config"]["psf_head"] == "veran_otf"
    assert saved_branch["settings"]["psf_shape_loss"] == "poisson_kl"

    # Explicit conflicting --psf-head pixel_softmax on --branch-from STILL raises ValueError
    with pytest.raises(ValueError, match="differ"):
        run_psfr_train(
            parse_args(
                [
                    "psfr",
                    "train",
                    str(train_csv),
                    "--branch-from",
                    str(ckpt_path),
                    "--checkpoint",
                    str(tmp_path / "veran_branch_conflict.pt"),
                    "--no-probes",
                    "--psf-head",
                    "pixel_softmax",
                    "--dim",
                    "16",
                    "--decoder-dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--frame-chunk",
                    "2",
                    "--grad-accum",
                    "1",
                    "--max-steps",
                    "3",
                    "--device",
                    "cpu",
                    "--seed",
                    "19",
                ]
            )
        )


def test_psfr_eval_per_filter_geometry_52mas_and_physical_metrics(tmp_path: Path) -> None:
    """Verify per-filter StampGridGeometry (52.77 mas/px & blue-edge MTF cutoff), pixel_integration, and Strehl/FWHM/EE50."""
    import json
    from types import SimpleNamespace
    import numpy as np
    from ultimate_project.evaluation.psfr_eval import (
        analytical_pixel_scale_mas,
        build_stamp_grid_geometry,
        load_filter_curve,
        run_psfr_eval,
    )
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for per-filter psfr eval test")

    # 1. load_filter_curve honors pixel_integration auto-default (True when pixel_scale_mas given) & explicit override
    ircs_auto_npz = tmp_path / "ircs_j_52mas.npz"
    np.savez(
        ircs_auto_npz,
        wavelengths_nm=np.array([1170.0, 1250.0, 1330.0], dtype=np.float64),
        throughput=np.array([0.5, 1.0, 0.5], dtype=np.float64),
        pixel_scale_mas=np.array(52.77, dtype=np.float64),
        reference_spectrum=np.array("photon_flat_flam"),
        zenith_angle_deg=np.array(30.0, dtype=np.float64),
        parallactic_angle_deg=np.array(15.0, dtype=np.float64),
        rel_trim_tol=np.array(1e-3, dtype=np.float64),
        name=np.array("IRCS_J52"),
    )
    f_auto = load_filter_curve(ircs_auto_npz)
    assert f_auto.pixel_scale_mas == pytest.approx(52.77)
    assert f_auto.pixel_integration is True
    assert f_auto.reference_spectrum == "photon_flat_flam"
    assert f_auto.zenith_angle_deg == pytest.approx(30.0)
    assert f_auto.parallactic_angle_deg == pytest.approx(15.0)

    ircs_off_npz = tmp_path / "ircs_j_52mas_nosinc.npz"
    np.savez(
        ircs_off_npz,
        wavelengths_nm=np.array([1170.0, 1250.0, 1330.0], dtype=np.float64),
        throughput=np.array([0.5, 1.0, 0.5], dtype=np.float64),
        pixel_scale_mas=np.array(52.77, dtype=np.float64),
        pixel_integration=np.array(False),
        name=np.array("IRCS_J52_NOSINC"),
    )
    f_off = load_filter_curve(ircs_off_npz)
    assert f_off.pixel_scale_mas == pytest.approx(52.77)
    assert f_off.pixel_integration is False

    # 2. Per-filter StampGridGeometry shifts radial scale by gamma_eff and MTF cutoff to lam_eff / lam_min
    px_nat = analytical_pixel_scale_mas(f_auto.effective_wavelength_nm, pupil_diameter_px=256, fft_size=512)
    gamma_eff = 52.77 / px_nat
    g_coarse = build_stamp_grid_geometry(
        128,
        pupil_diameter_px=256,
        fft_size=512,
        patch_grid=32,
        scale_lam_d_per_px=gamma_eff * 256.0 / 512.0,
        mtf_cutoff_u_norm=f_auto.effective_wavelength_nm / 1170.0,
    )
    assert g_coarse.scale_lam_d_per_px == pytest.approx(gamma_eff * 0.5)
    assert g_coarse.r_lam_d.max() > 100.0
    assert not g_coarse.beyond_cutoff_mask.any()

    g_broad = build_stamp_grid_geometry(
        128,
        pupil_diameter_px=256,
        fft_size=512,
        patch_grid=32,
        mtf_cutoff_u_norm=1250.0 / 1170.0,
    )
    blue_band_mask = (g_broad.u_norm > 1.0 + 1e-6) & (g_broad.u_norm <= (1250.0 / 1170.0) - 1e-6)
    assert blue_band_mask.any()
    assert not g_broad.beyond_cutoff_mask[blue_band_mask].any()

    # 3. End-to-end psfr eval with mixed native J/H/Ks + 52.77 mas/px IRCS custom filter
    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"pf_tr_{i}", pupil, seed=4300 + i, run_id=f"pf_tr_{i}", with_probe=False
        )
        _write_mini_supervised_specula_exposure(
            tmp_path / f"pf_va_{i}", pupil, seed=4400 + i, run_id=f"pf_va_{i}", with_probe=False
        )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir", "pf_tr_0", "pf_tr_1"]) + "\n", encoding="utf-8")
    val_csv.write_text("\n".join(["exposure_dir", "pf_va_0", "pf_va_1"]) + "\n", encoding="utf-8")

    eval_dev = str(_best_test_device())
    ckpt = tmp_path / "veran_pf.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="veran_otf",
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device=eval_dev,
            seed=31,
        )
    )

    eval_dir = tmp_path / "eval_pf"
    summary = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=eval_dir,
            train_manifest=None,
            baseline_cache=None,
            tb_logdir=None,
            filter_curve=[ircs_auto_npz, ircs_off_npz],
            check_gt_propagation=False,
            save_predictions=False,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )
    poly = summary["polychromatic_on_axis"]
    assert poly["filters"] == ["IRCS_J", "IRCS_H", "IRCS_Kp", "IRCS_J52", "IRCS_J52_NOSINC"]
    for fname in poly["filters"]:
        fsec = poly["by_filter"][fname]
        for mk in (
            "strehl",
            "strehl_true",
            "strehl_abs_error",
            "fwhm_mas",
            "fwhm_true_mas",
            "fwhm_abs_error_mas",
            "ee50_mas",
            "ee50_true_mas",
            "ee50_abs_error_mas",
        ):
            assert math.isfinite(fsec[mk]), f"Non-finite {mk} for {fname}"
        assert fsec["strehl"] > 0.0
        assert fsec["strehl_true"] > 0.0
        assert fsec["fwhm_mas"] > 0.0
        assert fsec["ee50_mas"] > 0.0
    assert poly["by_filter"]["IRCS_J52"]["pixel_scale_mas"] == pytest.approx(52.77)

    # Check summary.json (strict allow_nan=False) & metrics.npz
    on_disk = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["polychromatic_on_axis"]["overall"]["strehl"] > 0.0
    with np.load(eval_dir / "metrics.npz", allow_pickle=False) as mz:
        for k in ("polychromatic_strehl", "polychromatic_fwhm_mas", "polychromatic_ee50_mas"):
            assert k in mz.files
            assert mz[k].shape == (2, 5)
            assert np.isfinite(mz[k]).all()
            assert (mz[k] > 0.0).all()
        assert mz["polychromatic_radial_dex_by_filter"].shape[0] == 5
        assert mz["polychromatic_mtf_pred_radial_by_filter"].shape[0] == 5


def test_read_tar_npy_direct_readinto_parity_aligned_unaligned_and_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _read_tar_npy full-array readinto fast-path, caller-owned fh reuse, memmap retention, and short-read errors."""
    import io
    import numpy as np
    from ultimate_project.data.specula import (
        TarArraySlice,
        _read_dir_npy,
        _read_tar_blob_bytes,
        _read_tar_npy,
    )

    arr_f64 = np.linspace(-7.25, 11.5, 42, dtype="<f8").reshape(6, 7)
    arr_f32 = np.linspace(0.1, 3.9, 20, dtype="<f4").reshape(4, 5)
    arr_0d = np.array(42.5, dtype="<f8")
    arr_empty = np.empty((0, 4), dtype="<f4")

    # Save unpacked .npy references for bitwise parity checks
    ref_f64_path = tmp_path / "ref_f64.npy"
    ref_f32_path = tmp_path / "ref_f32.npy"
    np.save(ref_f64_path, arr_f64)
    np.save(ref_f32_path, arr_f32)

    # Pack aligned (offset=0, offset=16) and unaligned (offset=3, offset=5) arrays + a raw blob into one binary container
    blob_payload = b'{"run_id": "unit_blob", "n_frames": 3}'
    raw = bytearray()
    off_aligned_f64 = 0
    raw.extend(arr_f64.tobytes())
    raw.extend(b"XYZ")  # shift by 3 bytes -> unaligned for float64 (8B) and float32 (4B)
    off_unaligned_f64 = len(raw)
    assert off_unaligned_f64 % 8 != 0
    raw.extend(arr_f64.tobytes())
    raw.extend(b"QQ")  # keep unaligned for float32 (4B)
    off_unaligned_f32 = len(raw)
    assert off_unaligned_f32 % 4 != 0
    raw.extend(arr_f32.tobytes())
    pad = (8 - (len(raw) % 8)) % 8
    raw.extend(b"\x00" * pad)
    off_aligned_0d = len(raw)
    raw.extend(arr_0d.tobytes())
    off_blob = len(raw)
    raw.extend(blob_payload)

    bin_path = tmp_path / "container.tar"
    bin_path.write_bytes(bytes(raw))

    sl_al_f64 = TarArraySlice(offset=off_aligned_f64, size=arr_f64.nbytes, dtype_str="<f8", shape=arr_f64.shape)
    sl_un_f64 = TarArraySlice(offset=off_unaligned_f64, size=arr_f64.nbytes, dtype_str="<f8", shape=arr_f64.shape)
    sl_un_f32 = TarArraySlice(offset=off_unaligned_f32, size=arr_f32.nbytes, dtype_str="<f4", shape=arr_f32.shape)
    sl_al_0d = TarArraySlice(offset=off_aligned_0d, size=arr_0d.nbytes, dtype_str="<f8", shape=())
    sl_empty = TarArraySlice(offset=0, size=0, dtype_str="<f4", shape=(0, 4))

    dir_f64 = _read_dir_npy(ref_f64_path)
    dir_f64_as_f32 = _read_dir_npy(ref_f64_path, out_dtype=np.float32)
    dir_f32_as_f64 = _read_dir_npy(ref_f32_path, out_dtype=np.float64)

    # 1. indices=None MUST bypass np.memmap for both aligned and unaligned offsets and match unpacked .npy bitwise
    real_memmap = np.memmap

    def _forbid_memmap(*args: object, **kwargs: object) -> object:
        raise AssertionError("np.memmap must not be invoked when indices is None")

    monkeypatch.setattr(np, "memmap", _forbid_memmap)
    for sl in (sl_al_f64, sl_un_f64):
        got_same = _read_tar_npy(bin_path, sl)
        got_cast = _read_tar_npy(bin_path, sl, out_dtype=np.float32)
        assert got_same.dtype == np.float64 and got_same.flags["C_CONTIGUOUS"]
        assert got_cast.dtype == np.float32 and got_cast.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(got_same, dir_f64)
        np.testing.assert_array_equal(got_cast, dir_f64_as_f32)

    got_f32_as_f64 = _read_tar_npy(bin_path, sl_un_f32, out_dtype=np.float64)
    np.testing.assert_array_equal(got_f32_as_f64, dir_f32_as_f64)
    np.testing.assert_array_equal(_read_tar_npy(bin_path, sl_al_0d), arr_0d)
    got_empty = _read_tar_npy(bin_path, sl_empty, out_dtype=np.float64)
    assert got_empty.shape == (0, 4) and got_empty.dtype == np.float64
    assert arr_empty.shape == got_empty.shape

    # 2. Caller-owned fh is reused without closing across _read_tar_npy and _read_tar_blob_bytes
    with bin_path.open("rb") as fh:
        np.testing.assert_array_equal(_read_tar_npy(bin_path, sl_un_f64, fh=fh), dir_f64)
        assert not fh.closed
        np.testing.assert_array_equal(_read_tar_npy(bin_path, sl_un_f32, out_dtype=np.float64, fh=fh), dir_f32_as_f64)
        assert not fh.closed
        got_blob = _read_tar_blob_bytes(bin_path, off_blob, len(blob_payload), fh=fh)
        assert got_blob == blob_payload
        assert not fh.closed

    # 3. Looping readinto handles partial chunk reads seamlessly
    class _ChunkedReader:
        def __init__(self, data: bytes, max_chunk: int = 7) -> None:
            self._buf = io.BytesIO(data)
            self._max = max_chunk

        def seek(self, pos: int) -> int:
            return self._buf.seek(pos)

        def readinto(self, mv: memoryview) -> int:
            chunk = self._buf.read(min(len(mv), self._max))
            n = len(chunk)
            mv[:n] = chunk
            return n

    chunked_fh = _ChunkedReader(bytes(raw), max_chunk=11)
    np.testing.assert_array_equal(_read_tar_npy(bin_path, sl_un_f64, fh=chunked_fh), dir_f64)  # type: ignore[arg-type]
    assert _read_tar_blob_bytes(bin_path, off_blob, len(blob_payload), fh=chunked_fh) == blob_payload  # type: ignore[arg-type]

    # 4. Short/truncated reads and mismatched slice sizes raise ValueError
    trunc_path = tmp_path / "truncated.tar"
    trunc_path.write_bytes(arr_f64.tobytes()[: arr_f64.nbytes - 5])
    sl_trunc = TarArraySlice(offset=0, size=arr_f64.nbytes, dtype_str="<f8", shape=arr_f64.shape)
    with pytest.raises(ValueError, match="Short read"):
        _read_tar_npy(trunc_path, sl_trunc)
    with trunc_path.open("rb") as tfh:
        with pytest.raises(ValueError, match="Short read"):
            _read_tar_npy(trunc_path, sl_trunc, fh=tfh)
        assert not tfh.closed
        with pytest.raises(ValueError, match="Short read"):
            _read_tar_blob_bytes(trunc_path, 0, arr_f64.nbytes, fh=tfh)
        assert not tfh.closed

    sl_bad_size = TarArraySlice(offset=0, size=arr_f64.nbytes + 8, dtype_str="<f8", shape=arr_f64.shape)
    with pytest.raises(ValueError, match="byte size mismatch"):
        _read_tar_npy(bin_path, sl_bad_size)

    # 5. Sub-indexed reads (indices is not None) retain np.memmap and keep caller-owned fh open
    memmap_calls = 0

    def _counting_memmap(*args: object, **kwargs: object) -> object:
        nonlocal memmap_calls
        memmap_calls += 1
        return real_memmap(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(np, "memmap", _counting_memmap)
    with bin_path.open("rb") as fh:
        sub_al = _read_tar_npy(bin_path, sl_al_f64, indices=[1, 4], out_dtype=np.float32, fh=fh)
        sub_un = _read_tar_npy(bin_path, sl_un_f64, indices=[1, 4], out_dtype=np.float32, fh=fh)
        assert not fh.closed
    assert memmap_calls == 2
    np.testing.assert_array_equal(sub_al, arr_f64[[1, 4]].astype(np.float32))
    np.testing.assert_array_equal(sub_un, arr_f64[[1, 4]].astype(np.float32))


def test_specula_eval_dataset_single_fd_tar_parity_and_num_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SpeculaEvalDataset <=1 .tar open/window, bitwise unpacked parity, and num_workers=2 zero-/dev/shm parity."""
    import pickle
    import numpy as np
    import ultimate_project.data as data_pkg
    import ultimate_project.data.specula as specula_mod
    from ultimate_project.cli import main as cli_main
    from ultimate_project.data import SpeculaEvalDataset
    from ultimate_project.data.specula import (
        _WorkerNumpyBridgeDataset,
        build_specula_dataloader,
        exposure_pupil,
        read_supervised_exposures,
    )
    from ultimate_project.evaluation.psfr_eval import (
        _load_eval_stamps_and_phase,
        resolve_exposure_pixel_scales_mas,
    )

    assert "SpeculaEvalDataset" in data_pkg.__all__
    assert "SpeculaEvalDataset" in specula_mod.__all__
    assert SpeculaEvalDataset is specula_mod.SpeculaEvalDataset

    obs_root = tmp_path / "obs_eval_ds"
    unpacked_root = tmp_path / "unpacked_eval_ds"
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0

    for obs_i in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / f"obs_{obs_i:06d}",
            pupil_f64,
            run_id=f"eval_ds_run_{obs_i}",
            campaign="reference_profile" if obs_i < 2 else "intermediate_profile",
            profile_ids=["good"] if obs_i < 2 else ["good", "moderate"],
            observation_index=obs_i,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[9.0, 14.0],
            interpolation_alpha=(0.5 if obs_i == 2 else None),
            num_windows=2,
            t_steps=3,
            modes=12,
            n_fields=10,
            seed=4500 + obs_i,
            unpacked_mirror_root=unpacked_root,
            include_long_exposures=False,
        )

    idx_dir = tmp_path / "idx_eval_ds"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0

    tar_refs = read_supervised_exposures(idx_dir / "train.csv")
    assert len(tar_refs) >= 2
    unpacked_dirs = [unpacked_root / ref.sample_key for ref in tar_refs]  # type: ignore[union-attr]
    pupil_np = calibrated_amplitude(exposure_pupil(tar_refs[0])).numpy()

    # 1. Single-FD .tar open count (<= 1 per window), meta.json read once, time_ticks.npy read once, 0 pupil.npy .tar reads
    for include_model in (True, False):
        ds_count = SpeculaEvalDataset(
            tar_refs,
            pupil_np,
            include_model_inputs=include_model,
            telemetry_names=["probe"],
            modes=12,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode="real",
            pupil_diameter_px=256,
            fft_size=512,
        )
        # Warm index cache once before counting per-window opens
        _ = specula_mod._load_index_npz(tar_refs[0].index_file)  # type: ignore[union-attr]

        tar_paths = {ref.tar_path.resolve() for ref in tar_refs}  # type: ignore[union-attr]
        orig_path_open = Path.open
        orig_read_blob = specula_mod._read_tar_blob_bytes
        orig_read_member = specula_mod._read_member_npy

        tar_opens = 0
        meta_reads = 0
        member_reads: list[str] = []

        def _spy_open(self: Path, *args: object, **kwargs: object) -> object:
            nonlocal tar_opens
            if self.resolve() in tar_paths:
                tar_opens += 1
            return orig_path_open(self, *args, **kwargs)  # type: ignore[arg-type]

        def _spy_blob(tar_path: Path, offset: int, size: int, *, fh: object = None) -> bytes:
            nonlocal meta_reads
            assert fh is not None, "SpeculaEvalDataset must pass single open fh to _read_tar_blob_bytes"
            meta_reads += 1
            return orig_read_blob(tar_path, offset, size, fh=fh)  # type: ignore[arg-type]

        def _spy_member(
            ref: object,
            field_name: str,
            *,
            indices: object = None,
            out_dtype: object = None,
            fh: object = None,
        ) -> np.ndarray:
            assert fh is not None, f"SpeculaEvalDataset must pass single open fh when reading {field_name}"
            member_reads.append(field_name)
            return orig_read_member(ref, field_name, indices=indices, out_dtype=out_dtype, fh=fh)  # type: ignore[arg-type]

        with monkeypatch.context() as mp:
            mp.setattr(Path, "open", _spy_open)
            mp.setattr(specula_mod, "_read_tar_blob_bytes", _spy_blob)
            mp.setattr(specula_mod, "_read_member_npy", _spy_member)

            for i in range(len(ds_count)):
                tar_opens = 0
                meta_reads = 0
                member_reads.clear()
                _ = ds_count[i]
                assert tar_opens == 1, f"Expected 1 .tar open per window, got {tar_opens}"
                # meta.json read once (+ 1 probe.npz blob read when include_model_inputs=True)
                assert meta_reads == (2 if include_model else 1)
                assert member_reads.count("time_ticks.npy") == (1 if include_model else 0)
                assert "pupil.npy" not in member_reads

    # 2. Bitwise parity (rtol=0, atol=0) vs unpacked directories across real, zero, and standalone modes
    for include_model, cmd_mode in ((True, "real"), (True, "zero"), (False, "real")):
        ds_tar = SpeculaEvalDataset(
            tar_refs,
            pupil_np,
            include_model_inputs=include_model,
            telemetry_names=["probe"],
            modes=12,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode=cmd_mode,
            pupil_diameter_px=256,
            fft_size=512,
        )
        ds_dir = SpeculaEvalDataset(
            unpacked_dirs,
            pupil_np,
            include_model_inputs=include_model,
            telemetry_names=["probe"],
            modes=12,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode=cmd_mode,
            pupil_diameter_px=256,
            fft_size=512,
        )
        for i in range(len(ds_tar)):
            s_tar = ds_tar[i]
            s_dir = ds_dir[i]

            assert s_tar["exp_idx"] == i
            assert s_tar["run_id"] == s_dir["run_id"]
            assert s_tar["campaign"] == s_dir["campaign"]
            assert s_tar["on_axis_idx"] == s_dir["on_axis_idx"]
            assert s_tar["n_frames"] == s_dir["n_frames"]
            assert s_tar["bands_nm"] == s_dir["bands_nm"]
            assert s_tar["j_mas"] == s_dir["j_mas"]
            assert s_tar["k_mas"] == s_dir["k_mas"]

            for tk in ("phase_gt", "field_ids", "field_xy", "true_stamps"):
                assert torch.is_tensor(s_tar[tk]) and torch.is_tensor(s_dir[tk])
                assert s_tar[tk].dtype == s_dir[tk].dtype
                torch.testing.assert_close(s_tar[tk], s_dir[tk], rtol=0.0, atol=0.0)
            assert s_tar["true_stamps"].dtype == torch.float64

            # Cross-check against existing psfr_eval readers
            ref_phase, ref_ids, ref_xy, ref_stamps, ref_on_axis, ref_nf = _load_eval_stamps_and_phase(
                unpacked_dirs[i], pupil_np
            )
            ref_j_mas, ref_k_mas = resolve_exposure_pixel_scales_mas(
                unpacked_dirs[i],
                s_tar["bands_nm"],
                pupil_diameter_px=256,
                fft_size=512,
            )
            assert s_tar["on_axis_idx"] == int(ref_on_axis[0])
            assert s_tar["n_frames"] == ref_nf
            assert s_tar["j_mas"] == ref_j_mas
            assert s_tar["k_mas"] == ref_k_mas
            np.testing.assert_array_equal(s_tar["phase_gt"].numpy(), ref_phase)
            np.testing.assert_array_equal(s_tar["field_ids"].numpy(), ref_ids)
            np.testing.assert_array_equal(s_tar["field_xy"].numpy(), ref_xy)
            np.testing.assert_array_equal(s_tar["true_stamps"].numpy(), ref_stamps)

            if include_model:
                assert torch.is_tensor(s_tar["frames"]) and s_tar["frames"].dtype == torch.float32
                assert torch.is_tensor(s_tar["commands"]) and s_tar["commands"].dtype == torch.float32
                torch.testing.assert_close(s_tar["frames"], s_dir["frames"], rtol=0.0, atol=0.0)
                torch.testing.assert_close(s_tar["commands"], s_dir["commands"], rtol=0.0, atol=0.0)
                if cmd_mode == "zero":
                    assert torch.count_nonzero(s_tar["commands"]).item() == 0
                else:
                    assert torch.count_nonzero(s_tar["commands"]).item() > 0
                assert set(s_tar["telemetry"].keys()) == {"probe"}
                torch.testing.assert_close(
                    s_tar["telemetry"]["probe"][0], s_dir["telemetry"]["probe"][0], rtol=0.0, atol=0.0
                )
                torch.testing.assert_close(
                    s_tar["telemetry"]["probe"][1], s_dir["telemetry"]["probe"][1], rtol=0.0, atol=0.0
                )
            else:
                assert "frames" not in s_tar
                assert "commands" not in s_tar
                assert "telemetry" not in s_tar

    # 3. Per-rank indices slicing preserves global exp_idx, and dataset is spawn-picklable
    ds_rank1 = SpeculaEvalDataset(
        tar_refs,
        pupil_np,
        include_model_inputs=True,
        telemetry_names=["probe"],
        modes=12,
        indices=range(1, len(tar_refs), 2),
    )
    assert len(pickle.dumps(ds_rank1)) > 0
    assert [ds_rank1[i]["exp_idx"] for i in range(len(ds_rank1))] == list(range(1, len(tar_refs), 2))

    # 4. build_specula_dataloader(..., num_workers=2) parity vs num_workers=0 with zero worker /dev/shm tensors
    def _assert_no_torch_tensors(obj: object) -> None:
        assert not torch.is_tensor(obj), "Worker payload must not contain torch.Tensor (avoids /dev/shm shm_open)"
        if isinstance(obj, dict):
            for v in obj.values():
                _assert_no_torch_tensors(v)
        elif isinstance(obj, (tuple, list)):
            for v in obj:
                _assert_no_torch_tensors(v)

    for include_model in (True, False):
        ds_w = SpeculaEvalDataset(
            tar_refs,
            pupil_np,
            include_model_inputs=include_model,
            telemetry_names=["probe"],
            modes=12,
        )
        loader_0 = build_specula_dataloader(ds_w, num_workers=0, device="cpu")
        loader_2 = build_specula_dataloader(ds_w, num_workers=2, device="cpu")
        assert isinstance(loader_2.dataset, _WorkerNumpyBridgeDataset)
        _assert_no_torch_tensors(loader_2.dataset[0])

        items_0 = list(loader_0)
        items_2 = list(loader_2)
        assert len(items_0) == len(items_2) == len(tar_refs)
        for a, b in zip(items_0, items_2, strict=True):
            assert a.keys() == b.keys()
            for k in a:
                va, vb = a[k], b[k]
                assert type(va) is type(vb), f"Type mismatch on key {k}: {type(va)} vs {type(vb)}"
                if torch.is_tensor(va):
                    assert va.dtype == vb.dtype
                    torch.testing.assert_close(va, vb, rtol=0.0, atol=0.0)
                elif isinstance(va, dict):
                    assert va.keys() == vb.keys()
                    for tk in va:
                        torch.testing.assert_close(va[tk][0], vb[tk][0], rtol=0.0, atol=0.0)
                        torch.testing.assert_close(va[tk][1], vb[tk][1], rtol=0.0, atol=0.0)
                else:
                    assert va == vb

    # 5. Validation guards reject mismatched pupil or command delay steps
    wrong_pupil = np.zeros_like(pupil_np)
    wrong_pupil[16:32, 16:32] = 1.0
    ds_bad_pupil = SpeculaEvalDataset(tar_refs[:1], wrong_pupil, include_model_inputs=False)
    with pytest.raises(ValueError, match="registered pupil differs"):
        _ = ds_bad_pupil[0]

    ds_bad_delay = SpeculaEvalDataset(
        tar_refs[:1], pupil_np, include_model_inputs=True, modes=12, command_delay_steps=2
    )
    with pytest.raises(ValueError, match="applied_command_delay_steps"):
        _ = ds_bad_delay[0]


@pytest.mark.parametrize("device", _available_devices())
def test_evaluate_psf_stamp_batch_device_float64_parity_and_physics(device: str) -> None:
    """Verify device-native torch.float64 stamp reductions match NumPy float64 (rtol=1e-12, atol=1e-12) and physics."""
    import gc
    import numpy as np
    from ultimate_project.evaluation.psfr_eval import (
        RADIAL_SIGNIFICANCE_FACTOR,
        RADIAL_ZONES,
        _DEVICE_GEOM_CACHE,
        _adaptive_gaussian_centroids_batch,
        _inscribed_wing_r2_max,
        _quadrupole_moments_batch,
        _resolve_stamp_metric_device,
        build_stamp_grid_geometry,
        compute_stamp_wing_and_mtf_metrics,
        evaluate_psf_stamp_batch,
    )

    def _numpy_reference(
        pred_np: np.ndarray,
        targ_np: np.ndarray,
        scales_mas: np.ndarray,
        geom: object,
        *,
        eps: float = 1e-12,
        mtf_eps: float = 1e-6,
    ) -> dict[str, np.ndarray]:
        p_c = np.maximum(np.asarray(pred_np, dtype=np.float64), 0.0)
        q_c = np.asarray(targ_np, dtype=np.float64)
        f_p = p_c.sum(axis=(-2, -1))
        f_q = q_c.sum(axis=(-2, -1))
        p = np.where(f_p[:, None, None] > eps, p_c / np.maximum(f_p[:, None, None], eps), 0.0)
        q = np.where(f_q[:, None, None] > eps, q_c / np.maximum(f_q[:, None, None], eps), 0.0)

        px_c = np.where(f_p > eps, (p * geom.xs_px[None, None, :]).sum(axis=(-2, -1)), 0.0)  # type: ignore[attr-defined]
        py_c = np.where(f_p > eps, (p * geom.ys_px[None, :, None]).sum(axis=(-2, -1)), 0.0)  # type: ignore[attr-defined]
        qx_c = np.where(f_q > eps, (q * geom.xs_px[None, None, :]).sum(axis=(-2, -1)), 0.0)  # type: ignore[attr-defined]
        qy_c = np.where(f_q > eps, (q * geom.ys_px[None, :, None]).sum(axis=(-2, -1)), 0.0)  # type: ignore[attr-defined]

        s = geom.stamp  # type: ignore[attr-defined]
        i_p = p_c.reshape(-1, s * s) @ geom.radial_proj  # type: ignore[attr-defined]
        i_q = q_c.reshape(-1, s * s) @ geom.radial_proj  # type: ignore[attr-defined]
        dex_bins = np.abs(np.log10((i_p + eps) / (i_q + eps)))

        out: dict[str, np.ndarray] = {
            "flux_pred": f_p,
            "flux_true": f_q,
            "flux_abs_error": np.abs(f_p - f_q),
            "flux_sq_error": (f_p - f_q) ** 2,
            "centroid_error_mas": np.hypot(px_c - qx_c, py_c - qy_c) * scales_mas,
            "radial_pred": i_p,
            "radial_true": i_q,
            "radial_dex": dex_bins,
        }
        sig_floor = RADIAL_SIGNIFICANCE_FACTOR * eps
        for zone in RADIAL_ZONES:
            z_mask = np.array([z == zone for z in geom.radial_zones], dtype=bool)  # type: ignore[attr-defined]
            z_dex = dex_bins[:, z_mask]
            z_true = i_q[:, z_mask]
            active = z_true > sig_floor
            cnt = active.sum(axis=-1)
            out[f"radial_dex_{zone}"] = np.where(
                cnt > 0,
                (z_dex * active).sum(axis=-1) / np.maximum(cnt, 1),
                z_dex.mean(axis=-1),
            )

        h_d = 0.5 * (np.sqrt(p + eps) - np.sqrt(q + eps)) ** 2
        h_c = h_d[:, geom.mask_core].sum(axis=-1)  # type: ignore[attr-defined]
        h_a = h_d[:, geom.mask_ao].sum(axis=-1)  # type: ignore[attr-defined]
        h_w = h_d[:, geom.mask_wings].sum(axis=-1)  # type: ignore[attr-defined]
        h_t = h_c + h_a + h_w
        out.update(
            {
                "hellinger_sq_core": h_c,
                "hellinger_sq_ao_control": h_a,
                "hellinger_sq_super_nyquist_wings": h_w,
                "hellinger_sq": h_t,
                "hellinger_core": np.sqrt(h_c),
                "hellinger_ao_control": np.sqrt(h_a),
                "hellinger_super_nyquist_wings": np.sqrt(h_w),
                "hellinger": np.sqrt(h_t),
            }
        )

        qpx, qpy = _adaptive_gaussian_centroids_batch(p, f_p, px_c, py_c, geom, eps=eps)  # type: ignore[arg-type]
        qqx, qqy = _adaptive_gaussian_centroids_batch(q, f_q, qx_c, qy_c, geom, eps=eps)  # type: ignore[arg-type]
        r2p = _inscribed_wing_r2_max(qpx, qpy, geom)  # type: ignore[arg-type]
        r2q = _inscribed_wing_r2_max(qqx, qqy, geom)  # type: ignore[arg-type]
        r2s = np.where(f_p > eps, np.minimum(r2p, r2q), r2q)
        qm_p = _quadrupole_moments_batch(p, qpx, qpy, geom, r2_max=r2s, eps=eps)  # type: ignore[arg-type]
        qm_q = _quadrupole_moments_batch(q, qqx, qqy, geom, r2_max=r2s, eps=eps)  # type: ignore[arg-type]
        for pref in ("core", "wing"):
            out[f"{pref}_e1_pred"] = qm_p[f"{pref}_e1"]
            out[f"{pref}_e2_pred"] = qm_p[f"{pref}_e2"]
            out[f"{pref}_r2_pred"] = qm_p[f"{pref}_r2"]
            out[f"{pref}_e1_true"] = qm_q[f"{pref}_e1"]
            out[f"{pref}_e2_true"] = qm_q[f"{pref}_e2"]
            out[f"{pref}_r2_true"] = qm_q[f"{pref}_r2"]
            out[f"{pref}_ellipticity_error"] = np.hypot(
                qm_p[f"{pref}_e1"] - qm_q[f"{pref}_e1"],
                qm_p[f"{pref}_e2"] - qm_q[f"{pref}_e2"],
            )
            out[f"{pref}_r2_rel_error"] = np.abs(qm_p[f"{pref}_r2"] - qm_q[f"{pref}_r2"]) / (
                qm_q[f"{pref}_r2"] + mtf_eps
            )

        mp2 = np.abs(np.fft.fftshift(np.fft.fft2(p, axes=(-2, -1)), axes=(-2, -1)))
        mq2 = np.abs(np.fft.fftshift(np.fft.fft2(q, axes=(-2, -1)), axes=(-2, -1)))
        mpr = mp2.reshape(-1, s * s) @ geom.mtf_proj  # type: ignore[attr-defined]
        mqr = mq2.reshape(-1, s * s) @ geom.mtf_proj  # type: ignore[attr-defined]
        rel = np.abs(mpr - mqr) / (mqr + mtf_eps)
        out["mtf_pred_radial"] = mpr
        out["mtf_true_radial"] = mqr
        out["mtf_rel_error_curve"] = rel
        out["mtf_rel_error"] = rel[:, geom.mtf_passband_mask].mean(axis=-1)  # type: ignore[attr-defined]
        out["mtf_beyond_cutoff_pred"] = mp2[:, geom.beyond_cutoff_mask].max(axis=-1)  # type: ignore[attr-defined]
        out["mtf_beyond_cutoff_true"] = mq2[:, geom.beyond_cutoff_mask].max(axis=-1)  # type: ignore[attr-defined]
        return out

    # Explicit MPS -> CPU float64 device routing contract
    assert _resolve_stamp_metric_device(np.zeros((1, 4, 4)), np.zeros((1, 4, 4)), "mps") == torch.device("cpu")

    geom = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)

    # Construct 4 physically realistic Subaru 128x128 stamps (0.5 * lambda / D sampling):
    # 0: exact diffraction-limited band-limited Airy PSF (J-band, uncropped 64px pupil / 128 FFT -> exact 0 MTF > D/lam)
    # 1: linear tip/tilt shifted Airy PSF (+3.5 px in +x)
    # 2: +25% (log10(1.25) dex) super-Nyquist outer wing perturbation (r > 16 lam/D)
    # 3: anisotropic +x stretched outer halo (e1 > 0)
    yy_p, xx_p = np.ogrid[-32:32, -32:32]
    pupil_t = torch.from_numpy(((xx_p * xx_p + yy_p * yy_p) <= 31.5**2).astype(np.float32))
    cfg_subaru = ExposureConfig(stamp=128, fft_size=128, patch_grid=32, frame_chunk=1)

    phase_zero = torch.zeros((1, 1, 64, 64), dtype=torch.float64)
    airy_j = integrated_on_axis_psf(phase_zero, pupil_t, torch.tensor([1250.0], dtype=torch.float64), cfg_subaru)[0].numpy()

    # Exact linear ramp producing +3.5 px focal shift along +x in 128-FFT
    x_idx_p = torch.arange(64, dtype=torch.float64)[None, :]
    phase_tilt = (2.0 * math.pi * 3.5 * x_idx_p / 128.0).expand(1, 1, 64, 64)
    airy_shift = integrated_on_axis_psf(
        phase_tilt, pupil_t, torch.tensor([1250.0], dtype=torch.float64), cfg_subaru
    )[0].numpy()

    r_ld = geom.r_lam_d
    base_halo = (
        0.55 * np.exp(-0.5 * (r_ld / 1.2) ** 2)
        + 0.04 * np.exp(-0.5 * (r_ld / 7.5) ** 2)
        + 1.5e-3 * np.exp(-0.5 * (r_ld / 22.0) ** 2)
    )
    base_halo = base_halo / base_halo.sum() * 0.92
    wing_boost = base_halo.copy()
    wing_boost[geom.mask_wings] *= 1.25

    xs_ld = geom.xs_px[None, :] * geom.scale_lam_d_per_px
    ys_ld = geom.ys_px[:, None] * geom.scale_lam_d_per_px
    theta = np.arctan2(ys_ld, xs_ld)
    aniso_wing = base_halo.copy()
    aniso_wing[geom.mask_wings] *= 1.0 + 0.35 * np.cos(2.0 * theta[geom.mask_wings])

    targ_np = np.stack([airy_j, airy_j, base_halo, base_halo], axis=0).astype(np.float64)
    pred_np = np.stack([airy_j, airy_shift, wing_boost, aniso_wing], axis=0).astype(np.float32)
    scales = np.array([16.27262, 16.27262, 28.63981, 28.63981], dtype=np.float64)

    ref = _numpy_reference(pred_np, targ_np, scales, geom)

    pred_t = torch.from_numpy(pred_np).to(device=device)
    targ_t = torch.from_numpy(targ_np)
    if device == "cuda":
        targ_t = targ_t.to(device="cuda", dtype=torch.float64)

    # Run inside an active bfloat16 autocast context (when supported) to prove autocast is disabled internally
    ac_enabled = device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported())
    with torch.autocast(device, dtype=torch.bfloat16, enabled=ac_enabled):
        got = evaluate_psf_stamp_batch(
            pred_t,
            targ_t,
            pixel_scales_mas=scales,
            geometry=geom,
            dl_peaks=1.0,
            chunk_size=2,
            device=device,
        )

    for k, expected_arr in ref.items():
        actual_arr = got[k]
        assert isinstance(actual_arr, np.ndarray), f"Expected ndarray for {k}"
        assert actual_arr.dtype == np.float64, f"Expected float64 for {k}, got {actual_arr.dtype}"
        if k == "mtf_rel_error_curve":
            # Passband bins match to 1e-12; beyond-cutoff zero-signal bins divide ~1e-16 FFT ULP diff by mtf_eps=1e-6.
            np.testing.assert_allclose(
                actual_arr[:, geom.mtf_passband_mask],
                expected_arr[:, geom.mtf_passband_mask],
                rtol=1e-12,
                atol=1e-12,
                err_msg="Mismatch on mtf_rel_error_curve passband",
            )
            np.testing.assert_allclose(
                actual_arr, expected_arr, rtol=1e-12, atol=1e-10, err_msg=f"Mismatch on {k}"
            )
        else:
            np.testing.assert_allclose(actual_arr, expected_arr, rtol=1e-12, atol=1e-12, err_msg=f"Mismatch on {k}")

    # Physical invariants:
    # 0: diffraction-limited Airy Parseval flux <= 1 and zero MTF beyond u = D / lambda
    assert got["flux_true"][0] <= 1.0 + 1e-12
    assert got["mtf_beyond_cutoff_true"][0] < 1e-6
    assert got["mtf_beyond_cutoff_pred"][0] < 1e-6
    # 1: +3.5 px signed linear tip/tilt shift
    assert got["centroid_error_mas"][1] == pytest.approx(3.5 * 16.27262, rel=2e-2)
    # 2: +25% super-Nyquist wing perturbation -> log10(1.25) dex with 0 core/AO error
    assert got["radial_dex_super_nyquist_wings"][2] == pytest.approx(math.log10(1.25), abs=1e-4)
    assert got["radial_dex_core"][2] == pytest.approx(0.0, abs=1e-7)
    assert got["radial_dex_ao_control"][2] == pytest.approx(0.0, abs=1e-7)
    # 3: +x anisotropic outer halo stretching -> positive wing e1 and positive wing Hellinger
    assert got["wing_e1_pred"][3] > 0.05
    assert got["hellinger_super_nyquist_wings"][3] > 0.0

    # Single-stamp wrapper parity (returns Python float scalars + float64 1D curves)
    single = compute_stamp_wing_and_mtf_metrics(
        pred_t[2], targ_t[2], pixel_scale_mas=28.63981, dl_peak=1.0, device=device
    )
    assert isinstance(single["radial_dex_super_nyquist_wings"], float)
    assert isinstance(single["radial_dex"], np.ndarray) and single["radial_dex"].dtype == np.float64
    assert single["radial_dex_super_nyquist_wings"] == pytest.approx(
        float(ref["radial_dex_super_nyquist_wings"][2]), rel=1e-12, abs=1e-12
    )

    # Weakref geometry cache eviction check
    tmp_geom = build_stamp_grid_geometry(32, pupil_diameter_px=64, fft_size=128, patch_grid=8)
    tmp_id = id(tmp_geom)
    tmp_stamp = np.ones((1, 32, 32), dtype=np.float64) / (32 * 32)
    evaluate_psf_stamp_batch(tmp_stamp, tmp_stamp, pixel_scales_mas=16.0, geometry=tmp_geom, dl_peaks=1.0, device=device)
    assert any(k[0] == tmp_id for k in _DEVICE_GEOM_CACHE)
    del tmp_geom
    gc.collect()
    assert not any(k[0] == tmp_id for k in _DEVICE_GEOM_CACHE)


def _assert_nested_eval_parity(a: object, b: object, *, atol: float = 1e-12, path: str = "") -> None:
    import numpy as np

    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), f"Key mismatch at {path}: {a.keys()} vs {b.keys()}"
        for k in a:
            if k in ("output_dir",):
                continue
            _assert_nested_eval_parity(a[k], b[k], atol=atol, path=f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"Length mismatch at {path}"
        for idx, (va, vb) in enumerate(zip(a, b, strict=True)):
            _assert_nested_eval_parity(va, vb, atol=atol, path=f"{path}[{idx}]")
    elif isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        assert float(a) == pytest.approx(float(b), rel=0.0, abs=atol), f"Float mismatch at {path}: {a} vs {b}"
    else:
        assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


def test_psfr_eval_num_workers_parity_progress_logging_and_ddp_error_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify psfr eval --num-workers 0 vs 2 parity across pixel_softmax/veran_otf/GT, rank-0 ETA logs, and DDP error safety."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import ultimate_project.evaluation.psfr_eval as psfr_eval_mod
    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.training import run_psfr_train

    obs_root = tmp_path / "obs_eval_nw"
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0

    for obs_i in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / f"obs_{obs_i:06d}",
            pupil_f64,
            run_id=f"nw_eval_run_{obs_i}",
            campaign="reference_profile" if obs_i < 2 else "intermediate_profile",
            profile_ids=["good"] if obs_i < 2 else ["good", "moderate"],
            observation_index=obs_i,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[8.5, 14.0],
            interpolation_alpha=(0.4 if obs_i == 2 else None),
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=5200 + obs_i,
            include_long_exposures=False,
        )

    idx_dir = tmp_path / "idx_nw"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    val_csv = idx_dir / "val.csv"
    train_csv = idx_dir / "train.csv"

    def _compare_eval_dirs(d0: Path, d2: Path) -> None:
        s0 = json.loads((d0 / "summary.json").read_text(encoding="utf-8"))
        s2 = json.loads((d2 / "summary.json").read_text(encoding="utf-8"))
        _assert_nested_eval_parity(s0, s2, atol=1e-12)
        with np.load(d0 / "metrics.npz", allow_pickle=False) as m0, np.load(d2 / "metrics.npz", allow_pickle=False) as m2:
            assert set(m0.files) == set(m2.files)
            for k in m0.files:
                a0, a2 = m0[k], m2[k]
                if np.issubdtype(a0.dtype, np.floating):
                    np.testing.assert_allclose(a0, a2, rtol=0.0, atol=1e-12, err_msg=f"metrics.npz mismatch on {k}")
                else:
                    np.testing.assert_array_equal(a0, a2, err_msg=f"metrics.npz mismatch on {k}")

    # 1. Standalone --check-gt-propagation: num_workers=0 vs 2 parity + rank-0 stdout progress logging
    capsys.readouterr()
    gt_w0 = tmp_path / "gt_w0"
    gt_w2 = tmp_path / "gt_w2"
    run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=None,
            output_dir=gt_w0,
            check_gt_propagation=True,
            num_workers=0,
            patch_grid=32,
            frame_chunk=2,
            device="cpu",
        )
    )
    out_w0 = capsys.readouterr().out
    progress_lines = [ln for ln in out_w0.splitlines() if ln.startswith("[psfr eval] window ")]
    assert len(progress_lines) >= 2
    assert "[psfr eval] window 1/2 (50.0%) | elapsed " in progress_lines[0]
    assert " | ETA " in progress_lines[0]
    assert "[psfr eval] window 2/2 (100.0%) | elapsed " in progress_lines[-1]

    run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=None,
            output_dir=gt_w2,
            check_gt_propagation=True,
            num_workers=2,
            patch_grid=32,
            frame_chunk=2,
            device="cpu",
        )
    )
    _ = capsys.readouterr()
    _compare_eval_dirs(gt_w0, gt_w2)

    # 2. Verify non-zero DDP rank emits ZERO progress lines to stdout
    with monkeypatch.context() as mp:
        mp.setattr(psfr_eval_mod, "setup_distributed", lambda _dev: (False, 1, 1, 2, torch.device("cpu")))
        capsys.readouterr()
        run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=None,
                output_dir=tmp_path / "gt_rank1",
                check_gt_propagation=True,
                num_workers=0,
                patch_grid=32,
                frame_chunk=2,
                device="cpu",
            )
        )
        out_rank1 = capsys.readouterr().out
        assert "[psfr eval] window " not in out_rank1

    # 3. Model-backed num_workers=0 vs 2 parity across BOTH pixel_softmax and veran_otf checkpoints
    if hasattr(torch.optim, "Muon"):
        for head_name in ("pixel_softmax", "veran_otf"):
            ckpt = tmp_path / f"ckpt_{head_name}.pt"
            run_psfr_train(
                SimpleNamespace(
                    manifest=train_csv,
                    val_manifest=None,
                    checkpoint=ckpt,
                    no_probes=True,
                    psf_head=head_name,
                    dim=16,
                    decoder_dim=16,
                    heads=2,
                    encoder_pairs=1,
                    phase_depth=1,
                    psf_depth=1,
                    frame_chunk=2,
                    grad_accum=1,
                    max_steps=1,
                    device="cpu",
                    seed=23,
                )
            )
            ev0 = tmp_path / f"eval_{head_name}_w0"
            ev2 = tmp_path / f"eval_{head_name}_w2"
            for nw, out_d in ((0, ev0), (2, ev2)):
                run_psfr_eval(
                    SimpleNamespace(
                        manifest=val_csv,
                        checkpoint=ckpt,
                        output_dir=out_d,
                        check_gt_propagation=True,
                        save_predictions=False,
                        num_workers=nw,
                        query_chunk=8,
                        frame_chunk=2,
                        device="cpu",
                    )
                )
            _ = capsys.readouterr()
            _compare_eval_dirs(ev0, ev2)

    # 4. DDP collective shard-error propagation (simulated 2-rank all_gather_object):
    #    Rank 0 succeeds while rank 1 reports a shard ValueError -> rank 0 raises ValueError BEFORE results gather!
    gather_calls: list[object] = []

    class _FakeDist:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def barrier() -> None:
            return None

        @staticmethod
        def all_gather_object(out_list: list[object], local_obj: object) -> None:
            gather_calls.append(local_obj)
            assert len(gather_calls) == 1, "Must abort on shard error gather before gathering local_results"
            out_list[0] = local_obj
            out_list[1] = "ValueError: Simulated corrupted shard on rank 1"

    with monkeypatch.context() as mp:
        mp.setattr(psfr_eval_mod, "setup_distributed", lambda _dev: (True, 0, 0, 2, torch.device("cpu")))
        mp.setattr(psfr_eval_mod, "cleanup_distributed", lambda _flag: None)
        mp.setattr(psfr_eval_mod, "dist", _FakeDist)
        with pytest.raises(ValueError, match="Simulated corrupted shard on rank 1"):
            run_psfr_eval(
                SimpleNamespace(
                    manifest=val_csv,
                    checkpoint=None,
                    output_dir=tmp_path / "ddp_err_sim",
                    check_gt_propagation=True,
                    num_workers=0,
                    patch_grid=32,
                    frame_chunk=2,
                    device="cpu",
                )
            )
    assert gather_calls == [None]


def _ddp_eval_corrupt_rank1_worker(
    rank: int,
    world_size: int,
    port: int,
    manifest_str: str,
    out_dir_str: str,
    err_out_str: str,
) -> None:
    import os
    from types import SimpleNamespace
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    try:
        run_psfr_eval(
            SimpleNamespace(
                manifest=Path(manifest_str),
                checkpoint=None,
                output_dir=Path(out_dir_str),
                check_gt_propagation=True,
                num_workers=0,
                patch_grid=4,
                frame_chunk=2,
                device="cpu",
            )
        )
        Path(err_out_str).write_text("NO_ERROR", encoding="utf-8")
    except ValueError as exc:
        Path(err_out_str).write_text(f"ValueError: {exc}", encoding="utf-8")


@pytest.mark.ddp
def test_psfr_eval_two_rank_gloo_ddp_corrupt_shard_error_propagation(tmp_path: Path) -> None:
    """Verify 2-rank gloo DDP propagates a rank-1 shard ValueError cleanly across all ranks without hanging."""
    import json
    import numpy as np
    import torch.multiprocessing as mp

    port = _require_loopback_tcp_port()

    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[8:24, 8:24] = 1.0
    exp0 = tmp_path / "ddp_exp0"
    exp1 = tmp_path / "ddp_exp1_bad"
    for d, bad_wl in ((exp0, 1250.0), (exp1, 999.0)):
        d.mkdir()
        np.save(d / "pupil.npy", pupil)
        np.save(d / "residual_phase.npy", np.zeros((2, 32, 32), dtype=np.float32))
        np.save(d / "field_ids.npy", np.array([-1], dtype=np.int64))
        np.save(d / "field_xy_arcsec.npy", np.array([[0.0, 0.0]], dtype=np.float32))
        st = np.full((1, 8, 8), 2.0 / 64.0, dtype=np.float32)
        np.save(d / "psf_j.npy", st)
        np.save(d / "psf_k.npy", st)
        (d / "meta.json").write_text(
            json.dumps({"run_id": d.name, "n_frames": 2, "phase_wavelength_nm": bad_wl, "phase_unit": "rad"}),
            encoding="utf-8",
        )
    man = tmp_path / "ddp_corrupt.csv"
    man.write_text(f"exposure_dir\n{exp0}\n{exp1}\n", encoding="utf-8")

    err0 = tmp_path / "err_r0.txt"
    err1 = tmp_path / "err_r1.txt"
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_ddp_eval_corrupt_rank1_worker,
            args=(r, 2, port, str(man), str(tmp_path / "ddp_out"), str(err0 if r == 0 else err1)),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert not p.is_alive(), "DDP worker hung on collective barrier after rank-1 shard error!"
        assert p.exitcode == 0

    assert "1250 nm" in err0.read_text(encoding="utf-8")
    assert "1250 nm" in err1.read_text(encoding="utf-8")


@pytest.mark.parametrize("device", _available_devices())
def test_normalize_psf_stamps_parseval_aware_and_validation(device: str) -> None:
    # 1. Analytical Parseval pinhole limit: 128^2 / 512^2 = 1 / 16 = 0.0625.
    pinhole_step = torch.full((2, 128, 128), 1.0 / (512.0**2), device=device, dtype=torch.float32)
    assert pinhole_step.sum(dim=(-1, -2))[0].item() == pytest.approx(0.0625, rel=0.0, abs=1e-7)

    # Step-averaged pinhole at n_frames=100 is preserved un-divided (rtol=0, atol=0).
    out_pinhole_1x = normalize_psf_stamps(pinhole_step, n_frames=100)
    assert out_pinhole_1x.dtype == torch.float32
    assert out_pinhole_1x.device.type == device
    torch.testing.assert_close(out_pinhole_1x, pinhole_step, rtol=0.0, atol=0.0)

    # 100-frame summed pinhole (sum = 6.25 > 1 + 1e-4) is divided uniformly to 0.0625.
    out_pinhole_100x = normalize_psf_stamps(pinhole_step * 100.0, n_frames=100)
    assert out_pinhole_100x.dtype == torch.float32
    torch.testing.assert_close(out_pinhole_100x, pinhole_step, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        out_pinhole_100x.sum(dim=(-1, -2)),
        torch.full((2,), 0.0625, device=device, dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )

    # 2. 1x step-averaged Subaru J/K stamps (sum ~ 0.94..0.98) at n_frames=100 and n_frames=5000.
    torch.manual_seed(101)
    base = torch.rand(2, 3, 16, 16, device=device, dtype=torch.float32) + 0.05
    target_fluxes = torch.tensor([[0.94, 0.96, 0.98], [0.95, 0.97, 0.945]], device=device, dtype=torch.float32)
    step_avg_f32 = base / base.sum(dim=(-1, -2), keepdim=True) * target_fluxes[..., None, None]

    for n_fr in (1, 100, 5000):
        out_f32 = normalize_psf_stamps(step_avg_f32, n_frames=n_fr)
        assert out_f32.dtype == torch.float32
        torch.testing.assert_close(out_f32, step_avg_f32, rtol=0.0, atol=0.0)

        # Low-precision float16 and bfloat16 upcast cleanly to float32 at 1x.
        for low_dt in (torch.float16, torch.bfloat16):
            low = step_avg_f32.to(dtype=low_dt)
            out_low = normalize_psf_stamps(low, n_frames=n_fr)
            assert out_low.dtype == torch.float32
            torch.testing.assert_close(out_low, low.to(dtype=torch.float32), rtol=0.0, atol=0.0)

    if device != "mps":
        step_avg_f64 = step_avg_f32.to(dtype=torch.float64)
        for n_fr in (100, 5000):
            out_f64 = normalize_psf_stamps(step_avg_f64, n_frames=n_fr)
            assert out_f64.dtype == torch.float64
            torch.testing.assert_close(out_f64, step_avg_f64, rtol=0.0, atol=0.0)

    # All-zero tensor stays exact zero at 1x.
    zeros = torch.zeros(2, 8, 8, device=device, dtype=torch.float32)
    torch.testing.assert_close(normalize_psf_stamps(zeros, n_frames=100), zeros, rtol=0.0, atol=0.0)

    # 3. Mixed-flux n_frames=2 summed cube: bright on-axis (1.60 > 1+1e-4) + faint off-axis (0.80 <= 1+1e-4)
    # must divide the ENTIRE tensor uniformly by 2.0 -> (0.80, 0.40), NOT elementwise!
    unit_a = torch.full((8, 8), 1.0 / 64.0, device=device, dtype=torch.float32)
    mixed_2x = torch.stack((unit_a * 1.60, unit_a * 0.80), dim=0)
    mixed_norm = normalize_psf_stamps(mixed_2x, n_frames=2)
    torch.testing.assert_close(mixed_norm, mixed_2x / 2.0, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        mixed_norm.sum(dim=(-1, -2)),
        torch.tensor([0.80, 0.40], device=device, dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )

    # 4. Strict ValueError rejection on invalid n_frames, flux_atol, shapes, pixels, and flux overflows.
    for bad_n in (True, False, 0, -5, float("nan"), float("inf"), float("-inf"), "100", None):
        with pytest.raises(ValueError, match="n_frames"):
            normalize_psf_stamps(step_avg_f32, n_frames=bad_n)  # type: ignore[arg-type]

    for bad_atol in (True, False, -1e-4, float("nan"), float("inf"), float("-inf"), "1e-4", None):
        with pytest.raises(ValueError, match="flux_atol"):
            normalize_psf_stamps(step_avg_f32, n_frames=100, flux_atol=bad_atol)  # type: ignore[arg-type]

    for bad_shape in (
        torch.ones(16, device=device),
        torch.ones(2, 8, 10, device=device),
        torch.empty(2, 0, 0, device=device),
    ):
        with pytest.raises(ValueError, match="square"):
            normalize_psf_stamps(bad_shape, n_frames=100)

    # NaN / Inf / negative pixels rejected BEFORE scaling (even when total sum <= 1.0).
    for bad_val in (float("nan"), float("inf"), -1e-6):
        bad_px = step_avg_f32.clone()
        bad_px[0, 0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="finite and nonnegative"):
            normalize_psf_stamps(bad_px, n_frames=100)

    # n_frames == 1 overflow (sum = 1.05 > 1 + 1e-4) and corrupt n_frames == 100 cube (sum = 150.0 -> 1.50).
    with pytest.raises(ValueError, match="flux"):
        normalize_psf_stamps(unit_a[None] * 1.05, n_frames=1)
    with pytest.raises(ValueError, match="flux"):
        normalize_psf_stamps(unit_a[None] * 150.0, n_frames=100)

    # 5. End-to-end supervised_losses compatibility on 1x step-averaged and normalized summed targets.
    pupil = torch.ones(16, 16, device=device, dtype=torch.float32)
    phase = torch.zeros(2, 3, 16, 16, device=device, dtype=torch.float32)
    t_1x = normalize_psf_stamps(step_avg_f32, n_frames=100)
    t_from_sum = normalize_psf_stamps(step_avg_f32 * 100.0, n_frames=100)
    out = {"phase_j_rad": phase, "psf": t_1x}
    p1, s1, f1 = supervised_losses(out, phase, t_1x, pupil)
    p2, s2, f2 = supervised_losses(out, phase, t_from_sum, pupil)
    assert p1.item() == pytest.approx(0.0, abs=1e-6)
    assert s1.item() == pytest.approx(0.0, abs=1e-6)
    assert f1.item() == pytest.approx(0.0, abs=1e-6)
    torch.testing.assert_close(s1, s2, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(f1, f2, rtol=0.0, atol=1e-6)
    with pytest.raises(ValueError, match="n_frames"):
        supervised_losses(out, phase, step_avg_f32 * 100.0, pupil)


def test_chunked_baseline_streaming_exposure_wide_scale_locking(tmp_path: Path) -> None:
    import io
    import json
    import tarfile
    import numpy as np

    from ultimate_project.data.specula import (
        SpeculaEvalDataset,
        accumulate_mean_psf_baseline_shard,
        streaming_mean_psf_baseline,
    )
    from ultimate_project.optics import calibrated_amplitude

    rng = np.random.default_rng(2026)
    pupil = np.zeros((16, 16), dtype=np.float32)
    pupil[2:14, 2:14] = 1.0
    pupil_cal = calibrated_amplitude(pupil).numpy()

    n_fields = 6
    side = 8
    field_ids = np.array([-1, 0, 1, 2, 3, 4], dtype=np.int64)
    field_xy = np.array(
        [[0.0, 0.0], [-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [5.0, 5.0], [10.0, 0.0]],
        dtype=np.float32,
    )

    def _make_stamps(fluxes: list[float]) -> np.ndarray:
        raw = rng.uniform(0.1, 1.0, size=(len(fluxes), side, side)).astype(np.float64)
        raw /= raw.sum(axis=(-1, -2), keepdims=True)
        for i, fl in enumerate(fluxes):
            raw[i] *= float(fl)
        return raw.astype(np.float32)

    def _write_dir(
        exp_dir: Path,
        *,
        n_frames: int,
        psf_j: np.ndarray,
        psf_k: np.ndarray,
        run_id: str,
    ) -> Path:
        exp_dir.mkdir(parents=True, exist_ok=True)
        np.save(exp_dir / "pupil.npy", pupil)
        np.save(exp_dir / "field_ids.npy", field_ids)
        np.save(exp_dir / "field_xy_arcsec.npy", field_xy)
        np.save(exp_dir / "residual_phase.npy", np.zeros((n_frames, 16, 16), dtype=np.float32))
        np.save(exp_dir / "psf_j.npy", psf_j)
        np.save(exp_dir / "psf_k.npy", psf_k)
        (exp_dir / "meta.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "sample_kind": "training",
                    "n_frames": n_frames,
                    "bands_nm": [1250.0, 2200.0],
                    "phase_wavelength_nm": 1250.0,
                    "phase_unit": "rad",
                }
            ),
            encoding="utf-8",
        )
        return exp_dir

    def _write_tar(
        tar_path: Path,
        sample_key: str,
        *,
        n_frames: int,
        psf_j: np.ndarray,
        psf_k: np.ndarray,
        run_id: str,
    ) -> str:
        members: dict[str, bytes] = {}
        for name, arr in (
            ("pupil.npy", pupil),
            ("field_ids.npy", field_ids),
            ("field_xy_arcsec.npy", field_xy),
            ("residual_phase.npy", np.zeros((n_frames, 16, 16), dtype=np.float32)),
            ("psf_j.npy", psf_j),
            ("psf_k.npy", psf_k),
        ):
            buf = io.BytesIO()
            np.save(buf, arr)
            members[f"{sample_key}.{name}"] = buf.getvalue()
        meta_bytes = json.dumps(
            {
                "run_id": run_id,
                "sample_kind": "training",
                "n_frames": n_frames,
                "bands_nm": [1250.0, 2200.0],
                "phase_wavelength_nm": 1250.0,
                "phase_unit": "rad",
            }
        ).encode("utf-8")
        members[f"{sample_key}.meta.json"] = meta_bytes
        with tarfile.open(tar_path, mode="w:") as tf:
            for mname, payload in members.items():
                ti = tarfile.TarInfo(name=mname)
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
        return f"{tar_path}#{sample_key}"

    def _eval_dataset_mean(refs: list[Path | str]) -> np.ndarray:
        ds = SpeculaEvalDataset(
            refs,
            pupil_cal,
            include_model_inputs=False,
        )
        return np.mean([ds[i]["true_stamps"].numpy() for i in range(len(ds))], axis=0)

    # 1. Step-averaged .tar shards (sum ~ 0.90..0.97, preserved at 1x across n_frames=100 and n_frames=5000).
    tar_j0 = _make_stamps([0.96, 0.95, 0.94, 0.93, 0.92, 0.90])
    tar_k0 = _make_stamps([0.97, 0.96, 0.95, 0.94, 0.93, 0.91])
    tar_j1 = _make_stamps([0.95, 0.94, 0.93, 0.92, 0.91, 0.90])
    tar_k1 = _make_stamps([0.96, 0.95, 0.94, 0.93, 0.92, 0.91])
    tar_ref0 = _write_tar(
        tmp_path / "step_avg_0.tar", "w0000", n_frames=100, psf_j=tar_j0, psf_k=tar_k0, run_id="tar_r0"
    )
    tar_ref1 = _write_tar(
        tmp_path / "step_avg_1.tar", "w0001", n_frames=5000, psf_j=tar_j1, psf_k=tar_k1, run_id="tar_r1"
    )
    tar_refs: list[Path | str] = [tar_ref0, tar_ref1]
    expected_tar = _eval_dataset_mean(tar_refs)
    stream_tar = streaming_mean_psf_baseline(tar_refs, field_chunk=2)
    shard_sum_tar, shard_n_tar = accumulate_mean_psf_baseline_shard(
        tar_refs,
        pupil_np=pupil_cal,
        ref_field_ids=field_ids,
        ref_field_xy=field_xy,
        stamp_side=side,
        field_chunk=2,
    )
    assert shard_n_tar == 2
    np.testing.assert_allclose(stream_tar, expected_tar, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(shard_sum_tar / shard_n_tar, expected_tar, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        stream_tar[:, 0], 0.5 * (tar_j0.astype(np.float64) + tar_j1.astype(np.float64)), rtol=0.0, atol=1e-12
    )

    # 2. Standard n_frames-summed fixtures (n_frames=100).
    sum_j0 = _make_stamps([0.94, 0.92, 0.90, 0.88, 0.86, 0.84])
    sum_k0 = _make_stamps([0.96, 0.95, 0.93, 0.91, 0.89, 0.87])
    dir_summed = _write_dir(
        tmp_path / "summed_100",
        n_frames=100,
        psf_j=(sum_j0 * 100.0).astype(np.float32),
        psf_k=(sum_k0 * 100.0).astype(np.float32),
        run_id="sum_r0",
    )
    expected_summed = _eval_dataset_mean([dir_summed])
    stream_summed = streaming_mean_psf_baseline([dir_summed], field_chunk=2)
    shard_sum_s, shard_n_s = accumulate_mean_psf_baseline_shard(
        [dir_summed],
        pupil_np=pupil_cal,
        ref_field_ids=field_ids,
        ref_field_xy=field_xy,
        stamp_side=side,
        field_chunk=2,
    )
    assert shard_n_s == 1
    np.testing.assert_allclose(stream_summed, expected_summed, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(shard_sum_s / shard_n_s, expected_summed, rtol=0.0, atol=1e-12)

    # 3. Multi-exposure manifest mixing:
    #    - Exposure 0: 1x step-averaged .tar (sum ~ 0.90..0.97)
    #    - Exposure 1: n_frames=2 summed exposure whose chunk 0 (fields 0..1) has raw_flux = 0.80 <= 1.0,
    #      chunk 1 (fields 2..3, start=2 > 0) has raw_flux = 1.60 > 1.0 + 1e-4, and chunk 2 (fields 4..5)
    #      has raw_flux = 0.70 <= 1.0 (testing [0:start] back-adjustment AND prior-exposure non-mutation!).
    late_trigger_j = _make_stamps([0.80, 0.80, 1.60, 1.60, 0.70, 0.70])
    late_trigger_k = _make_stamps([0.75, 0.85, 1.50, 1.70, 0.65, 0.75])
    dir_late = _write_dir(
        tmp_path / "late_trigger_2x",
        n_frames=2,
        psf_j=late_trigger_j,
        psf_k=late_trigger_k,
        run_id="late_r1",
    )
    mixed_refs: list[Path | str] = [tar_ref0, dir_late]
    expected_mixed = _eval_dataset_mean(mixed_refs)
    stream_mixed = streaming_mean_psf_baseline(mixed_refs, field_chunk=2)
    shard_sum_m, shard_n_m = accumulate_mean_psf_baseline_shard(
        mixed_refs,
        pupil_np=pupil_cal,
        ref_field_ids=field_ids,
        ref_field_xy=field_xy,
        stamp_side=side,
        field_chunk=2,
    )
    assert shard_n_m == 2
    np.testing.assert_allclose(stream_mixed, expected_mixed, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(shard_sum_m / shard_n_m, expected_mixed, rtol=0.0, atol=1e-12)

    # Explicitly confirm exposure 0 in chunk 0 was NOT rescaled by 1/2 when exposure 1 flipped on chunk 1:
    expected_chunk0_j = 0.5 * (tar_j0[:2].astype(np.float64) + late_trigger_j[:2].astype(np.float64) / 2.0)
    expected_chunk2_j = 0.5 * (tar_j0[4:].astype(np.float64) + late_trigger_j[4:].astype(np.float64) / 2.0)
    np.testing.assert_allclose(stream_mixed[:2, 0], expected_chunk0_j, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(stream_mixed[4:, 0], expected_chunk2_j, rtol=0.0, atol=1e-12)

    # 4. Invalid inputs fail fast in both streaming_mean_psf_baseline and accumulate_mean_psf_baseline_shard.
    bad_neg_j = tar_j0.copy()
    bad_neg_j[3, 0, 0] = -1e-5
    dir_neg = _write_dir(tmp_path / "bad_neg", n_frames=2, psf_j=bad_neg_j, psf_k=tar_k0, run_id="bad_neg")
    with pytest.raises(ValueError, match="finite and nonnegative"):
        streaming_mean_psf_baseline([dir_neg], field_chunk=2)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        accumulate_mean_psf_baseline_shard(
            [dir_neg],
            pupil_np=pupil_cal,
            ref_field_ids=field_ids,
            ref_field_xy=field_xy,
            stamp_side=side,
            field_chunk=2,
        )

    bad_overflow_j = _make_stamps([0.80, 0.80, 3.00, 1.50, 0.70, 0.70])
    dir_overflow = _write_dir(
        tmp_path / "bad_overflow", n_frames=2, psf_j=bad_overflow_j, psf_k=tar_k0, run_id="bad_ovf"
    )
    with pytest.raises(ValueError, match="flux"):
        streaming_mean_psf_baseline([dir_overflow], field_chunk=2)
    with pytest.raises(ValueError, match="flux"):
        accumulate_mean_psf_baseline_shard(
            [dir_overflow],
            pupil_np=pupil_cal,
            ref_field_ids=field_ids,
            ref_field_xy=field_xy,
            stamp_side=side,
            field_chunk=2,
        )


def _write_mini_step_avg_or_summed_exposure(
    dest: Path,
    *,
    as_tar: bool,
    sample_key: str,
    pupil: "np.ndarray",
    field_ids: "np.ndarray",
    field_xy: "np.ndarray",
    n_frames: int,
    modes: int,
    frame_size: int = 28,
    stamp_side: int = 8,
    fft_size: int = 64,
    run_id: str,
    step_averaged: bool,
    seed: int,
) -> str:
    import io
    import json
    import tarfile
    import types
    import numpy as np

    rng = np.random.default_rng(seed)
    step_ns = 2_000_000
    ticks = np.arange(n_frames, dtype=np.int64) * step_ns + 10 * step_ns
    frames = rng.uniform(2.0, 20.0, size=(n_frames, frame_size, frame_size)).astype(np.float32)
    dm = rng.normal(0.0, 0.5, size=(n_frames, modes)).astype(np.float32)
    phase = (rng.normal(0.0, 0.25, size=(n_frames, pupil.shape[0], pupil.shape[1])) * (pupil > 0)).astype(np.float32)

    cfg_ns = types.SimpleNamespace(stamp=stamp_side, fft_size=fft_size, frame_chunk=min(25, n_frames), ref_nm=1250.0)
    ph_t = torch.from_numpy(phase)[None]
    pup_t = torch.from_numpy(pupil)
    on_j = integrated_on_axis_psf(ph_t, pup_t, torch.tensor([1250.0]), cfg_ns)[0].numpy().astype(np.float32)
    on_k = integrated_on_axis_psf(ph_t, pup_t, torch.tensor([2200.0]), cfg_ns)[0].numpy().astype(np.float32)

    n_f = len(field_ids)
    psf_j = np.empty((n_f, stamp_side, stamp_side), dtype=np.float32)
    psf_k = np.empty((n_f, stamp_side, stamp_side), dtype=np.float32)
    psf_j[0] = on_j
    psf_k[0] = on_k
    illum = pupil > 0
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, pupil.shape[0], dtype=np.float32),
        np.linspace(-1.0, 1.0, pupil.shape[1], dtype=np.float32),
        indexing="ij",
    )
    for fi in range(1, n_f):
        fx, fy = float(field_xy[fi, 0]), float(field_xy[fi, 1])
        r_arc = math.hypot(fx, fy)
        ang = math.atan2(fy, fx)
        # Genuine bandlimited Fraunhofer off-axis diffraction with anisoplanatic phase RMS increasing smoothly with |theta|.
        delta_smooth = (0.04 * r_arc) * (
            xx * math.cos(ang) + yy * math.sin(ang) + 0.5 * (xx * xx - yy * yy)
        )
        delta_rand = rng.normal(0.0, 0.05 * r_arc, size=phase.shape).astype(np.float32)
        ph_off_t = torch.from_numpy((phase + (delta_smooth + delta_rand) * illum).astype(np.float32))[None]
        psf_j[fi] = integrated_on_axis_psf(ph_off_t, pup_t, torch.tensor([1250.0]), cfg_ns)[0].numpy().astype(np.float32)
        psf_k[fi] = integrated_on_axis_psf(ph_off_t, pup_t, torch.tensor([2200.0]), cfg_ns)[0].numpy().astype(np.float32)

    scale = 1.0 if step_averaged else float(n_frames)
    psf_j_disk = (psf_j * scale).astype(np.float32)
    psf_k_disk = (psf_k * scale).astype(np.float32)

    meta = {
        "run_id": run_id,
        "sample_kind": "training",
        "n_frames": n_frames,
        "applied_command_delay_steps": 1,
        "bands_nm": [1250.0, 2200.0],
        "phase_wavelength_nm": 1250.0,
        "phase_unit": "rad",
        "stamp_size": stamp_side,
        "full_psf_size": fft_size,
    }
    arrays = {
        "pupil.npy": pupil,
        "shwfs_frames.npy": frames,
        "dm_commands.npy": dm,
        "time_ticks.npy": ticks,
        "dm_command_time_ticks.npy": ticks - step_ns,
        "residual_phase.npy": phase,
        "field_ids.npy": field_ids,
        "field_xy_arcsec.npy": field_xy,
        "psf_j.npy": psf_j_disk,
        "psf_k.npy": psf_k_disk,
    }
    if as_tar:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, mode="w:") as tf:
            for fname, arr in arrays.items():
                buf = io.BytesIO()
                np.save(buf, arr)
                payload = buf.getvalue()
                ti = tarfile.TarInfo(name=f"{sample_key}.{fname}")
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            meta_bytes = json.dumps(meta).encode("utf-8")
            ti_m = tarfile.TarInfo(name=f"{sample_key}.meta.json")
            ti_m.size = len(meta_bytes)
            tf.addfile(ti_m, io.BytesIO(meta_bytes))
        return f"{dest}#{sample_key}"

    dest.mkdir(parents=True, exist_ok=True)
    for fname, arr in arrays.items():
        np.save(dest / fname, arr)
    (dest / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return str(dest)


def test_psfr_eval_step_averaged_tar_gt_prop_polychromatic_and_stale_cache_healing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from types import SimpleNamespace
    import numpy as np

    from ultimate_project.cli import main as cli_main
    from ultimate_project.data.specula import streaming_mean_psf_baseline
    from ultimate_project.evaluation import psfr_eval

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for supervised psfr train + eval smoke")

    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[4:28, 4:28] = 1.0
    field_ids = np.array([-1, 0, 1, 2, 3], dtype=np.int64)
    field_xy = np.array(
        [[0.0, 0.0], [-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [10.0, 10.0]],
        dtype=np.float32,
    )

    # 1. Standalone --check-gt-propagation on 100-frame step-averaged .tar AND 100-frame summed dir.
    tar_100 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "gt_step_avg_100.tar",
        as_tar=True,
        sample_key="w0000",
        pupil=pupil,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=100,
        modes=6,
        stamp_side=8,
        fft_size=64,
        run_id="gt_tar_100",
        step_averaged=True,
        seed=11,
    )
    dir_100 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "gt_summed_100",
        as_tar=False,
        sample_key="",
        pupil=pupil,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=100,
        modes=6,
        stamp_side=8,
        fft_size=64,
        run_id="gt_dir_100",
        step_averaged=False,
        seed=11,
    )
    for label, entry in (("tar1x", tar_100), ("dir100x", dir_100)):
        man = tmp_path / f"gt_{label}.csv"
        man.write_text(f"exposure_dir\n{entry}\n", encoding="utf-8")
        out_dir = tmp_path / f"gt_out_{label}"
        assert (
            cli_main(
                [
                    "psfr",
                    "eval",
                    str(man),
                    "--check-gt-propagation",
                    "--patch-grid",
                    "4",
                    "--frame-chunk",
                    "25",
                    "--num-workers",
                    "0",
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )
        summary_gt = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        for band in ("J", "K"):
            m = summary_gt["gt_propagation"]["by_band"][band]
            assert m["hellinger"] == pytest.approx(0.0, abs=1e-6)
            assert m["flux_abs_error"] == pytest.approx(0.0, abs=1e-6)
            assert m["radial_dex_core"] == pytest.approx(0.0, abs=1e-6)
            assert m["radial_dex_ao_control"] == pytest.approx(0.0, abs=1e-6)
            assert m["radial_dex_super_nyquist_wings"] == pytest.approx(0.0, abs=1e-6)

    # 2. Train + eval both pixel_softmax and veran_otf on step-averaged .tar shards + polychromatic J/H/Ks.
    #    Place 4 illuminated 8x8 subapertures at opposite edges spanning ~240 px (0.9375 D) along both x and y so
    #    N_sub = 4 CPU speed is preserved while optical baselines span the full [256, 256] aperture diameter D.
    pupil_sub = np.zeros((256, 256), dtype=np.float32)
    pupil_sub[8:16, 120:128] = 1.0
    pupil_sub[240:248, 120:128] = 1.0
    pupil_sub[120:128, 8:16] = 1.0
    pupil_sub[120:128, 240:248] = 1.0
    tr0 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "tr0.tar",
        as_tar=True,
        sample_key="tr0",
        pupil=pupil_sub,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=2,
        modes=702,
        frame_size=224,
        stamp_side=128,
        fft_size=512,
        run_id="train_run_0",
        step_averaged=True,
        seed=21,
    )
    tr1 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "tr1.tar",
        as_tar=True,
        sample_key="tr1",
        pupil=pupil_sub,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=2,
        modes=702,
        frame_size=224,
        stamp_side=128,
        fft_size=512,
        run_id="train_run_1",
        step_averaged=True,
        seed=22,
    )
    va0 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "va0.tar",
        as_tar=True,
        sample_key="va0",
        pupil=pupil_sub,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=2,
        modes=702,
        frame_size=224,
        stamp_side=128,
        fft_size=512,
        run_id="val_run_0",
        step_averaged=True,
        seed=23,
    )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text(f"exposure_dir\n{tr0}\n{tr1}\n", encoding="utf-8")
    val_csv.write_text(f"exposure_dir\n{va0}\n", encoding="utf-8")

    pix_ckpt = tmp_path / "pix.pt"
    cache_path = tmp_path / "baseline_cache.npz"
    for head_name, ckpt_path in (("pixel_softmax", pix_ckpt), ("veran_otf", tmp_path / "veran.pt")):
        assert (
            cli_main(
                [
                    "psfr",
                    "train",
                    str(train_csv),
                    "--val-manifest",
                    str(val_csv),
                    "--checkpoint",
                    str(ckpt_path),
                    "--psf-head",
                    head_name,
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--frame-chunk",
                    "4",
                    "--val-queries",
                    "5",
                    "--epochs",
                    "1",
                    "--grad-accum",
                    "1",
                    "--num-workers",
                    "0",
                    "--no-probes",
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )
        eval_out = tmp_path / f"eval_{head_name}"
        eval_args = SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt_path,
            output_dir=eval_out,
            train_manifest=train_csv,
            baseline_cache=(cache_path if head_name == "pixel_softmax" else None),
            num_workers=0,
            frame_chunk=4,
            device="cpu",
        )
        summary = psfr_eval.run_psfr_eval(eval_args)
        for bname in ("J", "K"):
            bsec = summary["model"]["psf"]["by_band"][bname]
            assert math.isfinite(bsec["strehl_pred"]) and bsec["strehl_pred"] > 0.0
            assert math.isfinite(bsec["fwhm_pred_mas"]) and bsec["fwhm_pred_mas"] > 0.0
            assert 0.0 <= bsec["ee50_valid_fraction"] <= 1.0
        if head_name == "veran_otf":
            poly = summary["polychromatic_on_axis"]["by_filter"]
            for band_key in ("IRCS_J", "IRCS_H", "IRCS_Kp"):
                assert band_key in poly
                assert math.isfinite(poly[band_key]["strehl"])
                assert math.isfinite(poly[band_key]["radial_dex_core"])
                assert math.isfinite(poly[band_key]["flux_abs_error"])
                assert 0.0 < poly[band_key]["strehl_true"] <= 1.0 + 1e-4
        else:
            assert "polychromatic_on_axis" not in summary
            assert "polychromatic_on_axis" not in summary["model"]
        with np.load(eval_out / "metrics.npz", allow_pickle=False) as m_npz:
            pred_fluxes = m_npz["model_flux_pred"]
            assert bool((pred_fluxes > 0.0).all()) and bool((pred_fluxes <= 1.0 + 1e-4).all())
            # Genuine bandlimited Fraunhofer off-axis stamps obey the optical diffraction cutoff (mtf_beyond_cutoff < 1e-2)
            # and exhibit physically decreasing enclosed crop flux with off-axis radius |theta|.
            off_mtf_oob = m_npz["target_mtf_beyond_cutoff"][:, 1:, :]
            assert float(np.max(off_mtf_oob)) < 1e-2
            assert float(summary["model"]["psf"]["overall"]["mtf_beyond_cutoff_true"]) < 1e-2
            t_flux = m_npz["target_flux"]  # [N_exp, N_fields, 2]
            assert float(t_flux[0, 0, 0]) > float(t_flux[0, 1, 0]) > float(t_flux[0, 4, 0])
            assert float(t_flux[0, 0, 1]) > float(t_flux[0, 1, 1]) > float(t_flux[0, 4, 1])
            # Full-diameter sparse 4-subaperture baselines populate high-frequency passband MTF out past u_norm = 0.85.
            u_centers = m_npz["mtf_bin_centers_u_norm"]
            hi_pb = (u_centers >= 0.85) & (u_centers <= 1.0 + 1e-6)
            assert bool(hi_pb.any())
            assert float(np.max(m_npz["model_mtf_true_radial_by_band_zone"][:, 0, hi_pb])) > 1e-3

    # Verify fresh baseline_cache carries flux_normalization_version == 2 and exact 1x stamps.
    expected_base = streaming_mean_psf_baseline([tr0, tr1], field_chunk=2)
    with np.load(cache_path, allow_pickle=False) as c_fresh:
        assert int(c_fresh["flux_normalization_version"]) == 2
        np.testing.assert_allclose(c_fresh["mean_psf_stamps"], expected_base, rtol=0.0, atol=1e-12)
        c_pupil = c_fresh["pupil"].copy()
        c_ids = c_fresh["field_ids"].copy()
        c_xy = c_fresh["field_xy"].copy()

    # 3. Stale double-divided (1/100-scaled, unversioned) baseline cache:
    #    - Fails fast with ValueError when --train-manifest is omitted.
    stale_cache = tmp_path / "stale_cache.npz"
    np.savez_compressed(
        stale_cache,
        mean_psf_stamps=(expected_base / 100.0).astype(np.float64),
        field_ids=c_ids,
        field_xy=c_xy,
        pupil=c_pupil,
        num_exposures=np.asarray(2, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="stale"):
        psfr_eval.run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=pix_ckpt,
                output_dir=tmp_path / "eval_stale_fail",
                train_manifest=None,
                baseline_cache=stale_cache,
                num_workers=0,
                frame_chunk=4,
                device="cpu",
            )
        )

    #    - Automatically heals and atomically overwrites with flux_normalization_version == 2 when --train-manifest is given.
    psfr_eval.run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=pix_ckpt,
            output_dir=tmp_path / "eval_stale_healed",
            train_manifest=train_csv,
            baseline_cache=stale_cache,
            num_workers=0,
            frame_chunk=4,
            device="cpu",
        )
    )
    with np.load(stale_cache, allow_pickle=False) as c_healed:
        assert int(c_healed["flux_normalization_version"]) == 2
        np.testing.assert_allclose(c_healed["mean_psf_stamps"], expected_base, rtol=0.0, atol=1e-12)

    #    - Subsequent reuse without --train-manifest succeeds without rescanning train.csv!
    def _forbid_rescan(*_a, **_kw):
        raise AssertionError("Healed baseline_cache should be reused without rescanning train.csv")

    monkeypatch.setattr(psfr_eval, "accumulate_mean_psf_baseline_shard", _forbid_rescan)
    psfr_eval.run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=pix_ckpt,
            output_dir=tmp_path / "eval_healed_reuse",
            train_manifest=None,
            baseline_cache=stale_cache,
            num_workers=0,
            frame_chunk=4,
            device="cpu",
        )
    )

    # 4. Corrupt caches (sum > 1 + 1e-4 or negative pixel) raise ValueError.
    for tag, bad_stamps in (
        ("overflow", expected_base * 2.5),
        ("negative", np.where(np.arange(expected_base.size).reshape(expected_base.shape) == 0, -1e-4, expected_base)),
    ):
        corrupt_cache = tmp_path / f"corrupt_{tag}.npz"
        np.savez_compressed(
            corrupt_cache,
            mean_psf_stamps=bad_stamps.astype(np.float64),
            field_ids=c_ids,
            field_xy=c_xy,
            pupil=c_pupil,
            flux_normalization_version=np.asarray(2, dtype=np.int64),
        )
        with pytest.raises(ValueError, match="invalid mean_psf_stamps"):
            psfr_eval.run_psfr_eval(
                SimpleNamespace(
                    manifest=val_csv,
                    checkpoint=pix_ckpt,
                    output_dir=tmp_path / f"eval_corrupt_{tag}",
                    train_manifest=train_csv,
                    baseline_cache=corrupt_cache,
                    num_workers=0,
                    frame_chunk=4,
                    device="cpu",
                )
            )


def _ddp_eval_stale_cache_heal_worker(
    rank: int,
    world_size: int,
    port: int,
    val_manifest_str: str,
    train_manifest_str: str,
    ckpt_str: str,
    cache_str: str,
    out_dir_str: str,
) -> None:
    import os
    from types import SimpleNamespace
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    run_psfr_eval(
        SimpleNamespace(
            manifest=Path(val_manifest_str),
            checkpoint=Path(ckpt_str),
            output_dir=Path(out_dir_str),
            train_manifest=Path(train_manifest_str),
            baseline_cache=Path(cache_str),
            num_workers=0,
            frame_chunk=4,
            device="cpu",
        )
    )


@pytest.mark.ddp
def test_psfr_eval_two_rank_gloo_ddp_stale_baseline_cache_healing(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict
    from types import SimpleNamespace
    import numpy as np
    import torch.multiprocessing as mp

    from ultimate_project.data.specula import streaming_mean_psf_baseline
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval

    port = _require_loopback_tcp_port()

    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[4:28, 4:28] = 1.0
    field_ids = np.array([-1, 0, 1, 2], dtype=np.int64)
    field_xy = np.array([[0.0, 0.0], [-5.0, -5.0], [5.0, -5.0], [5.0, 5.0]], dtype=np.float32)

    tr0 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "ddp_tr0.tar",
        as_tar=True,
        sample_key="tr0",
        pupil=pupil,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=4,
        modes=6,
        stamp_side=8,
        fft_size=64,
        run_id="ddp_tr_0",
        step_averaged=True,
        seed=31,
    )
    tr1 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "ddp_tr1.tar",
        as_tar=True,
        sample_key="tr1",
        pupil=pupil,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=4,
        modes=6,
        stamp_side=8,
        fft_size=64,
        run_id="ddp_tr_1",
        step_averaged=True,
        seed=32,
    )
    va0 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "ddp_va0.tar",
        as_tar=True,
        sample_key="va0",
        pupil=pupil,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=4,
        modes=6,
        stamp_side=8,
        fft_size=64,
        run_id="ddp_va_0",
        step_averaged=True,
        seed=33,
    )
    va1 = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "ddp_va1.tar",
        as_tar=True,
        sample_key="va1",
        pupil=pupil,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=4,
        modes=6,
        stamp_side=8,
        fft_size=64,
        run_id="ddp_va_1",
        step_averaged=True,
        seed=34,
    )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text(f"exposure_dir\n{tr0}\n{tr1}\n", encoding="utf-8")
    val_csv.write_text(f"exposure_dir\n{va0}\n{va1}\n", encoding="utf-8")

    cfg = _mini_config(frame_chunk=4, stamp=8, fft_size=64, encoder_pairs=1, phase_depth=1, psf_depth=1)
    mdl = PSFReconstructionTransformer(pupil, cfg)
    ckpt = tmp_path / "ddp_model.pt"
    torch.save(
        {
            "model": mdl.state_dict(),
            "settings": {
                "config": asdict(cfg),
                "command_mode": "real",
                "cadence_s": 0.002,
                "command_delay_steps": 1,
                "telemetry_features": {},
            },
        },
        ckpt,
    )

    expected_base = streaming_mean_psf_baseline([tr0, tr1], field_chunk=2)
    stale_cache = tmp_path / "ddp_stale_cache.npz"
    np.savez_compressed(
        stale_cache,
        mean_psf_stamps=(expected_base / 100.0).astype(np.float64),
        field_ids=field_ids,
        field_xy=field_xy,
        pupil=calibrated_amplitude(pupil).numpy(),
        num_exposures=np.asarray(2, dtype=np.int64),
    )

    out_1r = tmp_path / "out_1r"
    s1 = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=train_csv,
            baseline_cache=None,
            num_workers=0,
            frame_chunk=4,
            device="cpu",
        )
    )

    out_2r = tmp_path / "out_2r"
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_ddp_eval_stale_cache_heal_worker,
            args=(r, 2, port, str(val_csv), str(train_csv), str(ckpt), str(stale_cache), str(out_2r)),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=45)
        assert not p.is_alive()
        assert p.exitcode == 0

    with np.load(stale_cache, allow_pickle=False) as healed:
        assert int(healed["flux_normalization_version"]) == 2
        np.testing.assert_allclose(healed["mean_psf_stamps"], expected_base, rtol=0.0, atol=1e-12)

    s2 = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    for k in ("flux_abs_error", "hellinger", "radial_dex_core", "radial_dex_super_nyquist_wings"):
        assert s2["baseline"]["psf"]["overall"][k] == pytest.approx(
            s1["baseline"]["psf"]["overall"][k], rel=1e-6, abs=1e-7
        )


def test_psfr_calibrate_flux_surgical_recovery_companions_and_branch_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    import numpy as np

    from ultimate_project.cli import main as cli_main
    from ultimate_project.data.specula import exposure_frames, exposure_phase_and_psf_queries, exposure_readings
    from ultimate_project.training.psfr_runners import (
        _FLUX_HEAD_STATE_KEYS,
        _solve_flux_head_fisher_lbfgs,
        companion_checkpoint_path,
        run_psfr_calibrate_flux,
    )

    # 0. Direct physical regression check for _solve_flux_head_fisher_lbfgs: verify non-zero flux.weight recovery
    #    of a realistic Subaru anisoplanatic + chromatic crop-flux law F_crop(theta, lambda) in [0.65, 0.985]
    #    on an RMSNorm-normalized D=192 query table (N_q = 512), beating the optimal constant-bias fit by >10x
    #    and recovering the ground-truth weight direction (cosine_similarity > 0.99).
    gen = torch.Generator().manual_seed(42)
    n_q_syn, dim_syn = 512, 192
    theta_x = (torch.rand(n_q_syn, generator=gen) * 2.0 - 1.0) * 10.5
    theta_y = (torch.rand(n_q_syn, generator=gen) * 2.0 - 1.0) * 10.5
    theta_r = torch.hypot(theta_x, theta_y) / 14.85
    wl_nm = 1170.0 + torch.rand(n_q_syn, generator=gen) * (2310.0 - 1170.0)
    log_wl = torch.log(wl_nm / 1650.0) / math.log(2310.0 / 1650.0)
    phys_feats = torch.stack(
        [theta_r, theta_r.square(), log_wl, theta_r * log_wl, theta_x / 10.5, theta_y / 10.5],
        dim=-1,
    )
    u_basis, _ = torch.linalg.qr(torch.randn(dim_syn, 6, generator=gen))
    raw_q = (phys_feats @ u_basis.T) * math.sqrt(dim_syn / 6.0) + 0.15 * torch.randn(n_q_syn, dim_syn, generator=gen)
    q_norm_syn = raw_q * torch.rsqrt(raw_q.square().mean(dim=-1, keepdim=True) + 1e-6)
    w_dir = (u_basis @ torch.tensor([-0.32, -0.10, 0.24, 0.06, 0.02, -0.02], dtype=torch.float32)).reshape(1, dim_syn)
    z_raw = (q_norm_syn @ w_dir.T).squeeze(-1)
    z_lo, z_hi = float(z_raw.min().item()), float(z_raw.max().item())
    logit_lo, logit_hi = math.log(0.66 / 0.34), math.log(0.982 / 0.018)
    w_scale = (logit_hi - logit_lo) / (z_hi - z_lo)
    w_true = w_dir * w_scale
    b_true = torch.tensor([logit_lo - w_scale * z_lo], dtype=torch.float32)
    f_true = torch.sigmoid(q_norm_syn @ w_true.T + b_true).squeeze(-1)
    assert float(f_true.min().item()) >= 0.65 and float(f_true.max().item()) <= 0.985
    const_bias_mae = float((f_true - f_true.median()).abs().mean().item())
    assert const_bias_mae > 0.05
    for ridge_val in (1e-5, 1e-3):
        w_cal, b_cal = _solve_flux_head_fisher_lbfgs(q_norm_syn, f_true, ridge=ridge_val)
        f_pred = torch.sigmoid(q_norm_syn @ w_cal.T + b_cal).squeeze(-1)
        post_mae = float((f_pred - f_true).abs().mean().item())
        cos_sim = float(torch.nn.functional.cosine_similarity(w_cal, w_true, dim=-1).item())
        assert post_mae < 0.1 * const_bias_mae, f"ridge={ridge_val}: post_mae={post_mae} vs const={const_bias_mae}"
        assert cos_sim > 0.99, f"ridge={ridge_val}: cosine_similarity={cos_sim}"

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required to generate training checkpoints for calibrate-flux")

    pupil = np.zeros((256, 256), dtype=np.float32)
    pupil[8:16, 120:128] = 1.0
    pupil[240:248, 120:128] = 1.0
    pupil[120:128, 8:16] = 1.0
    pupil[120:128, 240:248] = 1.0
    field_ids = np.array([-1, 0, 1, 2, 3, 4], dtype=np.int64)
    field_xy = np.array(
        [[0.0, 0.0], [-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [5.0, 5.0], [10.0, 0.0]],
        dtype=np.float32,
    )

    # 2 unique run_ids, 2 windows each (4 total rows) -> calibrate-flux must sample strictly 1 window/run_id = 2!
    exps = []
    for run_i in range(2):
        for win_i in range(2):
            exps.append(
                _write_mini_step_avg_or_summed_exposure(
                    tmp_path / f"cal_r{run_i}_w{win_i}.tar",
                    as_tar=True,
                    sample_key=f"r{run_i}_w{win_i}",
                    pupil=pupil,
                    field_ids=field_ids,
                    field_xy=field_xy,
                    n_frames=2,
                    modes=702,
                    frame_size=224,
                    stamp_side=128,
                    fft_size=512,
                    run_id=f"cal_run_{run_i}",
                    step_averaged=True,
                    seed=100 + 10 * run_i + win_i,
                )
            )
    val_exp = _write_mini_step_avg_or_summed_exposure(
        tmp_path / "cal_val.tar",
        as_tar=True,
        sample_key="val0",
        pupil=pupil,
        field_ids=field_ids,
        field_xy=field_xy,
        n_frames=2,
        modes=702,
        frame_size=224,
        stamp_side=128,
        fft_size=512,
        run_id="cal_val_run",
        step_averaged=True,
        seed=199,
    )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("exposure_dir\n" + "\n".join(exps) + "\n", encoding="utf-8")
    val_csv.write_text(f"exposure_dir\n{val_exp}\n", encoding="utf-8")

    # 1. Train pixel_softmax (2-group AdamW, encoder_lr_scale=1.0), pixel_softmax (4-group, encoder_lr_scale=0.25),
    #    and veran_otf checkpoints.
    def _train_ckpt(ckpt_path: Path, *, psf_head: str, enc_scale: float, epochs: int = 2) -> None:
        assert (
            cli_main(
                [
                    "psfr",
                    "train",
                    str(train_csv),
                    "--val-manifest",
                    str(val_csv),
                    "--checkpoint",
                    str(ckpt_path),
                    "--psf-head",
                    psf_head,
                    "--encoder-lr-scale",
                    str(enc_scale),
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--frame-chunk",
                    "4",
                    "--val-queries",
                    "6",
                    "--epochs",
                    str(epochs),
                    "--grad-accum",
                    "2",
                    "--num-workers",
                    "0",
                    "--no-probes",
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )

    pix2_ckpt = tmp_path / "pix2.pt"
    pix4_ckpt = tmp_path / "pix4.pt"
    veran_ckpt = tmp_path / "veran.pt"
    _train_ckpt(pix2_ckpt, psf_head="pixel_softmax", enc_scale=1.0, epochs=2)
    _train_ckpt(pix4_ckpt, psf_head="pixel_softmax", enc_scale=0.25, epochs=1)
    _train_ckpt(veran_ckpt, psf_head="veran_otf", enc_scale=1.0, epochs=1)

    pix2_best = companion_checkpoint_path(pix2_ckpt, "best")
    pix2_stable = companion_checkpoint_path(pix2_ckpt, "stable")
    assert pix2_ckpt.is_file() and pix2_best.is_file() and pix2_stable.is_file()

    # Corrupt flux bias to -4.5 (sigmoid ~ 0.011, mimicking 1/100 double-divided training),
    # ensuring pix2.best.pt shares bitwise-identical non-flux weights with pix2.pt while pix2.stable.pt differs!
    sd_final = torch.load(pix2_ckpt, map_location="cpu", weights_only=True)
    sd_final["model"]["psf_decoder.flux.bias"].fill_(-4.5)
    sd_final["model"]["psf_decoder.flux.weight"].zero_()
    torch.save(sd_final, pix2_ckpt)

    sd_best = torch.load(pix2_best, map_location="cpu", weights_only=True)
    sd_best["model"] = {k: v.clone() for k, v in sd_final["model"].items()}
    torch.save(sd_best, pix2_best)

    sd_stable = torch.load(pix2_stable, map_location="cpu", weights_only=True)
    sd_stable["model"]["psf_decoder.flux.bias"].fill_(-4.5)
    sd_stable["model"]["psf_decoder.flux.weight"].zero_()
    # Guarantee stable non-flux differs from best (even if 2 epochs had tiny updates).
    sd_stable["model"]["encoder.norm.weight"].add_(0.05)
    torch.save(sd_stable, pix2_stable)

    sd_pix4 = torch.load(pix4_ckpt, map_location="cpu", weights_only=True)
    sd_pix4["model"]["psf_decoder.flux.bias"].fill_(-4.5)
    sd_pix4["model"]["psf_decoder.flux.weight"].zero_()
    torch.save(sd_pix4, pix4_ckpt)

    # 2. veran_otf rejection with zero file mutations.
    veran_bytes_before = veran_ckpt.read_bytes()
    with pytest.raises(ValueError, match="pixel_softmax"):
        run_psfr_calibrate_flux(
            SimpleNamespace(
                manifest=train_csv,
                checkpoint=veran_ckpt,
                num_fields=6,
                chromatic_anchors=4,
                device="cpu",
            )
        )
    assert veran_ckpt.read_bytes() == veran_bytes_before
    assert not veran_ckpt.with_suffix(".pre_fluxcal.pt").exists()

    # 3. --output writes calibrated checkpoint without touching input checkpoint or creating backup.
    pix2_bytes_before = pix2_ckpt.read_bytes()
    out_only = tmp_path / "pix2_out_only.pt"
    run_psfr_calibrate_flux(
        SimpleNamespace(
            manifest=train_csv,
            checkpoint=pix2_ckpt,
            output=out_only,
            num_fields=6,
            chromatic_anchors=6,
            device="cpu",
        )
    )
    assert out_only.is_file()
    assert pix2_ckpt.read_bytes() == pix2_bytes_before
    assert not pix2_ckpt.with_suffix(".pre_fluxcal.pt").exists()

    # 4. In-place --include-companions with Muon unavailable + encode-call spy verifying exact q_norm reuse!
    encode_calls = 0
    orig_encode = PSFReconstructionTransformer.encode

    def _spy_encode(self, *args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(self, *args, **kwargs)

    monkeypatch.setattr(PSFReconstructionTransformer, "encode", _spy_encode)

    # Also test without torch.optim.Muon available (verifies Muon-free AdamW surgical state pop).
    real_muon = getattr(torch.optim, "Muon")
    monkeypatch.delattr(torch.optim, "Muon")

    saved_before = {
        p: torch.load(p, map_location="cpu", weights_only=True) for p in (pix2_best, pix2_ckpt, pix2_stable)
    }
    res = run_psfr_calibrate_flux(
        SimpleNamespace(
            manifest=train_csv,
            checkpoint=pix2_best,
            include_companions=True,
            max_exposures=256,
            num_fields=6,
            chromatic_anchors=8,
            ridge=1e-3,
            num_workers=0,
            frame_chunk=4,
            device="cpu",
            seed=0,
        )
    )

    # 2 unique run_ids -> 2 encode calls for .best.pt, 0 (REUSED!) for .pt, 2 for .stable.pt => exactly 4!
    assert res["num_exposures"] == 2
    assert encode_calls == 4
    assert res["checkpoints"][str(pix2_best.resolve())]["reused_q_norm"] is False
    assert res["checkpoints"][str(pix2_ckpt.resolve())]["reused_q_norm"] is True
    assert res["checkpoints"][str(pix2_stable.resolve())]["reused_q_norm"] is False

    # Verify atomic .pre_fluxcal.pt backups, bitwise non-flux equality, preserved settings/schedule,
    # >10x MAE reduction, and 2-group AdamW state pop.
    backup_bytes: dict[Path, bytes] = {}
    for p in (pix2_best, pix2_ckpt, pix2_stable):
        bkp = p.with_suffix(".pre_fluxcal.pt")
        assert bkp.is_file()
        backup_bytes[bkp] = bkp.read_bytes()
        after = torch.load(p, map_location="cpu", weights_only=True)
        before = saved_before[p]
        for k, v_old in before["model"].items():
            if k not in _FLUX_HEAD_STATE_KEYS:
                assert torch.equal(after["model"][k], v_old), f"Non-flux tensor {k} changed in {p.name}"
        assert after["settings"] == before["settings"]
        assert after["schedule"] == before["schedule"]
        cal = after["flux_head_calibration"]
        assert cal["pre_flux_mae"] / max(cal["post_flux_mae"], 1e-12) > 10.0
        assert 0.0 < cal["pred_flux_min"] <= cal["pred_flux_max"] <= 1.0
        popped = cal["popped_adamw_state_keys"]
        assert len(popped) == 2
        for pk in popped:
            assert pk not in after["optimizers"]["adamw"]["state"]
        # Non-flux AdamW entries still present.
        assert len(after["optimizers"]["adamw"]["state"]) == len(before["optimizers"]["adamw"]["state"]) - 2

    # Re-running in-place must preserve existing .pre_fluxcal.pt backups untouched!
    run_psfr_calibrate_flux(
        SimpleNamespace(
            manifest=train_csv,
            checkpoint=pix2_best,
            include_companions=True,
            num_fields=6,
            chromatic_anchors=4,
            device="cpu",
            seed=0,
        )
    )
    for bkp, orig_bytes in backup_bytes.items():
        assert bkp.read_bytes() == orig_bytes

    # 5. Verify 4-group AdamW (encoder_lr_scale=0.25) surgical state pop ALSO works without torch.optim.Muon!
    pix4_before = torch.load(pix4_ckpt, map_location="cpu", weights_only=True)
    assert len(pix4_before["optimizers"]["adamw"]["param_groups"]) == 4
    run_psfr_calibrate_flux(
        SimpleNamespace(
            manifest=train_csv,
            checkpoint=pix4_ckpt,
            num_fields=6,
            chromatic_anchors=4,
            device="cpu",
            seed=0,
        )
    )
    pix4_after = torch.load(pix4_ckpt, map_location="cpu", weights_only=True)
    popped4 = pix4_after["flux_head_calibration"]["popped_adamw_state_keys"]
    assert len(popped4) == 2
    for pk in popped4:
        assert pk not in pix4_after["optimizers"]["adamw"]["state"]
    assert len(pix4_after["optimizers"]["adamw"]["state"]) == len(pix4_before["optimizers"]["adamw"]["state"]) - 2

    # Restore Muon and verify:
    # (a) Parseval 0 < sum <= 1.0 across 1170..2310 nm (including unseen H-band 1650 nm) and unchanged phase & unit-flux Hellinger;
    # (b) Shock-free psfr train --branch-from pix2.stable.pt --consistency-weight 0.1!
    monkeypatch.setattr(torch.optim, "Muon", real_muon, raising=False)
    monkeypatch.setattr(PSFReconstructionTransformer, "encode", orig_encode)

    pre_loaded = torch.load(pix2_best.with_suffix(".pre_fluxcal.pt"), map_location="cpu", weights_only=True)
    post_loaded = torch.load(pix2_best, map_location="cpu", weights_only=True)
    cfg_eval = ExposureConfig(**post_loaded["settings"]["config"])
    mdl_pre = PSFReconstructionTransformer(pupil, cfg_eval).eval()
    mdl_post = PSFReconstructionTransformer(pupil, cfg_eval).eval()
    mdl_pre.load_state_dict(pre_loaded["model"], strict=True)
    mdl_post.load_state_dict(post_loaded["model"], strict=True)

    frames_v = exposure_frames(val_exp, pupil, 0.002)
    cmds_v = batch_tensor(exposure_readings(val_exp, [], 702, frames_v.shape[1], cadence_s=0.002)["dm"][0], "cpu")
    phase_v, queries_v, stamps_v = exposure_phase_and_psf_queries(val_exp, pupil, mode="val", num_fields=6)
    chroma_q = torch.tensor(
        [[[0.0, 0.0, wl] for wl in (1170.0, 1250.0, 1650.0, 2200.0, 2310.0)]], dtype=torch.float32
    )
    with torch.no_grad():
        out_pre = mdl_pre(frames_v, cmds_v, queries_v)
        out_post = mdl_post(frames_v, cmds_v, queries_v)
        chroma_psf = mdl_post(frames_v, cmds_v, chroma_q)["psf"]

    chroma_sums = chroma_psf.sum(dim=(-1, -2))
    assert bool((chroma_sums > 0.0).all()) and bool((chroma_sums <= 1.0).all())

    pup_t = torch.from_numpy(pupil)
    ph_pre, sh_pre, fl_pre = supervised_losses(out_pre, phase_v, stamps_v, pup_t)
    ph_post, sh_post, fl_post = supervised_losses(out_post, phase_v, stamps_v, pup_t)
    torch.testing.assert_close(ph_post, ph_pre, rtol=0.0, atol=1e-7)
    torch.testing.assert_close(sh_post, sh_pre, rtol=0.0, atol=1e-7)
    assert fl_post.item() < fl_pre.item() / 100.0

    # Shock-free --branch-from pix2.stable.pt --consistency-weight 0.1
    stable_before_branch = torch.load(pix2_stable, map_location="cpu", weights_only=True)
    n_s_step = int(stable_before_branch["global_step"])
    flux_keys = stable_before_branch["flux_head_calibration"]["popped_adamw_state_keys"]
    branched_ckpt = tmp_path / "pix2_branched.pt"
    assert (
        cli_main(
            [
                "psfr",
                "train",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--branch-from",
                str(pix2_stable),
                "--consistency-weight",
                "0.1",
                "--checkpoint",
                str(branched_ckpt),
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "4",
                "--val-queries",
                "6",
                "--max-steps",
                str(n_s_step + 1),
                "--grad-accum",
                "2",
                "--num-workers",
                "0",
                "--no-probes",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    branched_sd = torch.load(branched_ckpt, map_location="cpu", weights_only=True)
    adamw_st = branched_sd["optimizers"]["adamw"]["state"]
    for fk in flux_keys:
        assert int(adamw_st[fk]["step"].item()) == 1
    non_flux_steps = {
        int(v["step"].item()) for k, v in adamw_st.items() if k not in set(flux_keys) and "step" in v
    }
    assert non_flux_steps == {n_s_step + 1}


def test_spatial_2d_rope_scaling_coregistration_and_bf16_rmsnorm_warning_free() -> None:
    """Verify 0.5*patch_grid 2D spatial RoPE scaling, relative-offset/axis invariance, 1.0 rad step, and zero bf16 RMSNorm warnings."""
    import math
    import warnings
    from ultimate_project.models.densevit import ViT5Attention
    from ultimate_project.models.psfr import CommandFrameEncoder, OnAxisPhaseDecoder
    from ultimate_project.optics import generate_subaru_pupil

    # 1. Production 32x32 grid: 0.5*patch_grid == 16.0 scaling -> adjacent subapertures differ by 1.0 rotary unit
    cfg32 = ExposureConfig(
        frame_size=224, patch_grid=32, modes=16, command_tokens=2, dim=144, heads=6,
        encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=128, fft_size=512,
    )
    spatial = CommandFrameEncoder(cfg32)
    coords = spatial.patch_coords  # [1024, 2]
    # FourierPosEmbed stays on [-1, 1]^2 while rotary patch_coords scales to [-15.5, +15.5]^2
    assert float(spatial.pos_embed.get_coords().abs().max().item()) < 1.0
    assert float(coords.min().item()) == pytest.approx(-15.5, abs=1e-6)
    assert float(coords.max().item()) == pytest.approx(15.5, abs=1e-6)
    # Row-major: index 0 -> (x=-15.5, y=-15.5), index 1 -> (x=-14.5, y=-15.5), index 32 -> (x=-15.5, y=-14.5)
    assert torch.allclose(coords[1] - coords[0], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(coords[32] - coords[0], torch.tensor([0.0, 1.0]), atol=1e-6)

    # 2. 2D RoPE relative-offset invariance <R(q, r1), R(k, r2)> == f(r1 - r2), independent x/y rotation, and 1.0 rad fastest pair
    attn = ViT5Attention(dim=144, num_heads=6)
    gen = torch.Generator(device="cpu").manual_seed(77)
    q_vec = torch.randn((1, 6, 1, 24), generator=gen)
    k_vec = torch.randn((1, 6, 1, 24), generator=gen)

    r1 = torch.tensor([[3.5, -2.5]])
    r2 = torch.tensor([[1.5, 4.5]])
    shift = torch.tensor([[-7.25, 6.0]])
    rq1 = attn._apply_2d_rope(q_vec, r1, attn.patch_rope_x, attn.patch_rope_y)
    rk2 = attn._apply_2d_rope(k_vec, r2, attn.patch_rope_x, attn.patch_rope_y)
    rq1_s = attn._apply_2d_rope(q_vec, r1 + shift, attn.patch_rope_x, attn.patch_rope_y)
    rk2_s = attn._apply_2d_rope(k_vec, r2 + shift, attn.patch_rope_x, attn.patch_rope_y)
    dot_a = (rq1 * rk2).sum(dim=-1)
    dot_b = (rq1_s * rk2_s).sum(dim=-1)
    torch.testing.assert_close(dot_a, dot_b, atol=1e-6, rtol=1e-6)

    # Independent x vs y half-channel rotation
    half = 12
    rx_only = attn._apply_2d_rope(q_vec, torch.tensor([[5.0, 0.0]]), attn.patch_rope_x, attn.patch_rope_y)
    ry_only = attn._apply_2d_rope(q_vec, torch.tensor([[0.0, 5.0]]), attn.patch_rope_x, attn.patch_rope_y)
    torch.testing.assert_close(rx_only[..., half:], q_vec[..., half:], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(ry_only[..., :half], q_vec[..., :half], atol=1e-6, rtol=0.0)
    assert float((rx_only[..., :half] - q_vec[..., :half]).abs().max().item()) > 0.1
    assert float((ry_only[..., half:] - q_vec[..., half:]).abs().max().item()) > 0.1

    # Adjacent 32-grid subaperture step (|r1 - r2| == 1.0) rotates fastest pair (channels 0:2) by exactly 1.0 rad
    unit_q = torch.zeros((1, 6, 1, 24))
    unit_q[..., 0] = 1.0
    rot_step = attn._apply_2d_rope(unit_q, coords[1:2] - coords[0:1], attn.patch_rope_x, attn.patch_rope_y)
    assert float(rot_step[0, 0, 0, 0].item()) == pytest.approx(math.cos(1.0), abs=1e-6)
    assert float(rot_step[0, 0, 0, 1].item()) == pytest.approx(math.sin(1.0), abs=1e-6)

    # 3. Co-registration between CommandFrameEncoder.patch_coords and OnAxisPhaseDecoder query_coords
    pupil_sub = generate_subaru_pupil(npix=256)
    phase_dec = OnAxisPhaseDecoder(cfg32, pupil_sub)
    seen_coords: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_blk = phase_dec.blocks[0].forward

    def _capture_blk(x, *args, **kwargs):
        seen_coords.append((kwargs["coords"].detach().clone(), kwargs["memory_coords"].detach().clone()))
        return orig_blk(x, *args, **kwargs)

    phase_dec.blocks[0].forward = _capture_blk  # type: ignore[method-assign]
    active = illuminated_subapertures(pupil_sub, 32)
    assert int(active.numel()) == 788
    with torch.no_grad():
        phase_dec(torch.randn(1, active.numel(), 144), coords[active], pupil_sub)
    q_coords_seen, m_coords_seen = seen_coords[0]
    torch.testing.assert_close(q_coords_seen[active], m_coords_seen, atol=1e-6, rtol=0.0)

    # 4. Zero RMSNorm dtype-mismatch UserWarnings under bfloat16 autocast for both pixel_softmax and veran_otf
    for head in ("pixel_softmax", "veran_otf"):
        cfg_bf = _mini_config(
            frame_size=28, patch_grid=4, modes=6, command_tokens=2, dim=16, heads=2,
            encoder_pairs=2, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=8, fft_size=32,
            psf_head=head,
        )
        adapter = TelemetryAdapter(3, cfg_bf.dim)
        m_bf = PSFReconstructionTransformer(
            torch.ones((16, 16)), cfg_bf, telemetry_adapters={"wind": adapter}
        ).eval()
        fr = torch.rand((2, 3, 28, 28))
        cm = torch.randn((2, 3, 6))
        tel = {"wind": (torch.randn((2, 2, 3)), torch.tensor([[0.25, 1.75], [0.5, 1.5]]))}
        qs = torch.tensor([[[0.0, 0.0, 1250.0]]]).expand(2, -1, -1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out_bf = m_bf(fr, cm, qs, telemetry=tel)
        rms_warnings = [w for w in caught if "Mismatch dtype" in str(w.message) or "rms_norm" in str(w.message)]
        assert len(rms_warnings) == 0, f"Unexpected RMSNorm warnings for {head}: {[str(w.message) for w in rms_warnings]}"
        assert torch.isfinite(out_bf["phase_j_rad"]).all() and torch.isfinite(out_bf["psf"]).all()


@pytest.mark.parametrize("encoder_attention", ["interleaved", "omega"])
def test_encoder_bitwise_batch_independence_and_frame_block_isolation(encoder_attention: str) -> None:
    """B>=2 batch independence (rtol=0, atol=0), direct apply_frame_block temporal isolation, and cross-frame propagation."""
    from ultimate_project.models.psfr import FrameGroup, apply_frame_block, detector_spots

    torch.manual_seed(314)
    cfg = _mini_config(
        frame_size=28, patch_grid=4, modes=6, command_tokens=2, dim=16, heads=2,
        encoder_pairs=2, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=8, fft_size=32,
        encoder_attention=encoder_attention,
    )
    pupil = torch.ones((16, 16))
    model = PSFReconstructionTransformer(pupil, cfg).eval()

    frames = torch.rand((2, 4, 28, 28))
    commands = torch.randn((2, 4, 6))
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [3.0, -2.0, 2200.0]]]).expand(2, -1, -1)

    frames_b1 = frames.clone()
    frames_b1[1] = frames_b1[1] + 250.0
    commands_b1 = commands.clone()
    commands_b1[1] = commands_b1[1] - 40.0

    with torch.no_grad():
        mem_a = model.encode(frames, commands)
        mem_b = model.encode(frames_b1, commands_b1)
        out_a = model(frames, commands, queries)
        out_b = model(frames_b1, commands_b1, queries)

    # Sample b=0 is bitwise unchanged when sample b=1 is perturbed
    assert torch.equal(mem_a.subapertures[0], mem_b.subapertures[0])
    assert torch.equal(mem_a.commands[0], mem_b.commands[0])
    assert torch.equal(out_a["phase_j_rad"][0], out_b["phase_j_rad"][0])
    assert torch.equal(out_a["psf"][0], out_b["psf"][0])
    assert float((out_a["phase_j_rad"][1] - out_b["phase_j_rad"][1]).abs().max().item()) > 0.0

    # Direct apply_frame_block isolates frames bitwise (perturbing t=1 leaves t=0 bitwise identical)
    active = illuminated_subapertures(pupil, cfg.patch_grid)
    patch_ids = active.expand(2, 4, -1)
    rows = torch.arange(4).expand(2, -1)
    pixels = detector_spots(frames, cfg.patch_grid, rows[:, :, None], patch_ids)
    tokens, coords = model.encoder.spatial.embed_visible(pixels, patch_ids, commands)
    g_a = FrameGroup(rows, tokens.clone(), coords)
    tok_pert = tokens.clone()
    tok_pert[:, 1] = tok_pert[:, 1] + 50.0
    g_b = FrameGroup(rows, tok_pert, coords)
    with torch.no_grad():
        apply_frame_block(model.encoder.frame_blocks[0], g_a, cfg.num_registers, cfg.frame_chunk)
        apply_frame_block(model.encoder.frame_blocks[0], g_b, cfg.num_registers, cfg.frame_chunk)
    assert torch.equal(g_a.tokens[:, 0], g_b.tokens[:, 0])
    assert float((g_a.tokens[:, 1] - g_b.tokens[:, 1]).abs().max().item()) > 0.0

    # Full encoder propagates non-zero temporal influence from t=0 to t=T-1
    frames_t0 = frames.clone()
    frames_t0[:, 0] = frames_t0[:, 0] + 100.0
    with torch.no_grad():
        mem_t0 = model.encode(frames_t0, commands)
    assert float((mem_t0.subapertures[:, -1] - mem_a.subapertures[:, -1]).abs().max().item()) > 0.0


def test_dual_pupil_phase_amplitude_and_sub_1e6_dust_support() -> None:
    """320x320 phase_pupil_amplitude + 256x256 query_pupil preserves 256-px Veran plate scale and zeros <=1e-6 dust."""
    from ultimate_project.optics import SpectralFilter, generate_subaru_pupil

    query_pupil = generate_subaru_pupil(npix=256)
    phase_pupil = generate_subaru_pupil(npix=320)
    # Inject sub-1e-7 dust into blocked corner of phase_pupil and query_pupil
    phase_pupil_dust = phase_pupil.clone()
    phase_pupil_dust[0, 0] = 2.27e-13
    query_pupil_dust = query_pupil.clone()
    query_pupil_dust[0, 0] = 2.27e-13

    assert int(illuminated_subapertures(query_pupil_dust, 32).numel()) == int(
        illuminated_subapertures(query_pupil, 32).numel()
    )

    cfg = ExposureConfig(
        frame_size=224, patch_grid=32, modes=8, command_tokens=2, dim=16, heads=2,
        encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=64, fft_size=512,
        psf_head="veran_otf",
    )
    model = PSFReconstructionTransformer(
        query_pupil_dust, cfg, phase_pupil_amplitude=phase_pupil_dust
    ).eval()

    assert model.pupil.shape == (320, 320)
    assert model.query_pupil.shape == (256, 256)
    assert model.psf_decoder.pupil_shape == (256, 256)

    # Constant +1.5 rad phase head offset -> 1.5 rad on phase_pupil > 1e-6 and exact 0.0 on <= 1e-6 (including 2.27e-13 dust)
    with torch.no_grad():
        model.phase_decoder.phase_head.weight.zero_()
        model.phase_decoder.phase_head.bias.fill_(1.5)
        frames = torch.rand((1, 2, 224, 224))
        cmds = torch.randn((1, 2, 8))
        mem = model.encode(frames, cmds)
        phase_out = model.decode_phase(mem)
        assert phase_out.shape == (1, 2, 320, 320)
        illum = phase_pupil_dust > 1e-6
        torch.testing.assert_close(phase_out[:, :, illum], torch.full_like(phase_out[:, :, illum], 1.5), atol=1e-6, rtol=0.0)
        assert torch.equal(phase_out[:, :, ~illum], torch.zeros_like(phase_out[:, :, ~illum]))
        assert float(phase_out[:, :, 0, 0].abs().max().item()) == 0.0

        # query_filter_psf passes pupil_diameter_px=256 (query_pupil) without 320/256 magnification drift
        seen_pup_px: list[int | None] = []
        orig_qfp = model.psf_decoder.query_filter_psf

        def _spy_qfp(m, xy, sf, *, pupil_diameter_px=None):
            seen_pup_px.append(pupil_diameter_px)
            return orig_qfp(m, xy, sf, pupil_diameter_px=pupil_diameter_px)

        model.psf_decoder.query_filter_psf = _spy_qfp  # type: ignore[method-assign]
        psf_out = model.query_filter_psf(mem, torch.zeros((1, 1, 2)), SpectralFilter.monochromatic(1250.0, pixel_scale_mas=20.57))
        assert seen_pup_px == [256]
        assert psf_out.shape == (1, 1, 64, 64) and torch.isfinite(psf_out).all()

    # Dual-pupil on_axis_consistency (monochromatic & broadband at fft_size=512) and veran_parity_regularizers
    from ultimate_project.optics import canonical_h_filter, coherent_pupil_lag_otf, fit_exposure_mean_tilt
    from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS, _validate_pupil_tensor
    from ultimate_project.training.psfr_losses import veran_parity_regularizers

    q_oa = torch.tensor([[[0.0, 0.0, 1250.0], [4.0, -3.0, 2200.0]]])
    out_dual = model(frames, cmds, q_oa, return_veran_parity_aux=True)
    # 1. Flat-phase parity: zero phase on 320 vs 256 matches at query_pupil plate scale (~0 consistency loss)
    flat_outputs_mono = {
        "phase_j_rad": torch.zeros((1, 2, 320, 320)),
        "psf": integrated_on_axis_psf(
            torch.zeros((1, 2, 256, 256)), query_pupil, torch.tensor([1250.0]), cfg
        )[:, None],
    }
    loss_flat_mono = model.on_axis_consistency(flat_outputs_mono, q_oa[:, :1])
    assert torch.isfinite(loss_flat_mono) and float(loss_flat_mono.item()) < 5e-4

    hf3 = canonical_h_filter(3)
    from ultimate_project.optics import integrated_polychromatic_on_axis_psf
    flat_outputs_bb = {
        "phase_j_rad": torch.zeros((1, 2, 320, 320)),
        "psf": integrated_polychromatic_on_axis_psf(
            torch.zeros((1, 2, 256, 256)), query_pupil, hf3, cfg
        )[:, None],
    }
    loss_flat_bb = model.on_axis_consistency(flat_outputs_bb, q_oa[:, :1, :2], spectral_filter=hf3)
    assert torch.isfinite(loss_flat_bb) and float(loss_flat_bb.item()) < 5e-4

    # Live model outputs also pass on_axis_consistency cleanly at fft_size=512
    loss_live_cons = model.on_axis_consistency(out_dual, q_oa)
    assert torch.isfinite(loss_live_cons) and float(loss_live_cons.item()) >= 0.0

    # 2. veran_parity_regularizers resamples [B, T, 256, 256] on_axis_phase onto [320, 320] model.pupil cleanly
    target_phase_320 = torch.randn((1, 2, 320, 320))
    l_anchor, l_fov = veran_parity_regularizers(out_dual["veran_parity_aux"], target_phase_320, model.pupil)
    assert torch.isfinite(l_anchor) and float(l_anchor.item()) >= 0.0
    assert torch.isfinite(l_fov) and float(l_fov.item()) >= 0.0

    # 3. Dust-only pupil (0 < max <= PUPIL_SUPPORT_EPS) fails fast with ValueError across all pupil validators
    dust_only = torch.zeros((16, 16), dtype=torch.float32)
    dust_only[8, 8] = 0.5 * PUPIL_SUPPORT_EPS
    with pytest.raises(ValueError, match="illuminated"):
        _validate_pupil_tensor(dust_only)
    with pytest.raises(ValueError, match="illuminated"):
        calibrated_amplitude(dust_only)
    with pytest.raises(ValueError, match="illuminated"):
        integrated_on_axis_psf(
            torch.zeros((1, 1, 16, 16)),
            dust_only,
            torch.tensor([1250.0]),
            types.SimpleNamespace(fft_size=32, stamp=8, frame_chunk=1, ref_nm=1250.0),
        )
    with pytest.raises(ValueError, match="illuminated"):
        coherent_pupil_lag_otf(torch.zeros((1, 1, 16, 16)), dust_only, 1250.0)
    with pytest.raises(ValueError, match="illuminated"):
        fit_exposure_mean_tilt(torch.zeros((1, 1, 16, 16)), dust_only)


def test_group3_1_hellinger_conditioning_mixed_normalize_and_tf32_free_parity() -> None:
    """Analytical Hellinger value, all-4-loss zero-flux grad==0 & flux_logit isolation, mixed normalize_psf_stamps, and TF32-free parity."""
    import math
    from ultimate_project.training.psfr_losses import (
        PSF_SHAPE_LOSS_CHOICES,
        normalize_psf_stamps,
        psf_hellinger_flux_losses,
        veran_parity_regularizers,
    )

    # 1. Exact closed-form 2-pixel Hellinger value (embedded in 2x2 stamp with 2 zero pixels)
    p = torch.tensor([[[0.81, 0.19], [0.0, 0.0]]], dtype=torch.float32)
    q = torch.tensor([[[0.25, 0.75], [0.0, 0.0]]], dtype=torch.float32)
    expected_h2 = 0.5 * ((math.sqrt(0.81) - math.sqrt(0.25)) ** 2 + (math.sqrt(0.19) - math.sqrt(0.75)) ** 2)
    h2_val, flux_val = psf_hellinger_flux_losses(p, q, shape_loss="hellinger")
    assert float(h2_val.item()) == pytest.approx(expected_h2, abs=1e-6)
    assert float(flux_val.item()) == pytest.approx(0.0, abs=1e-12)

    # Negative predictions < -flux_atol raise ValueError; tiny float roundoff [-flux_atol, 0) clamps cleanly
    p_neg = p.clone()
    p_neg[0, 1, 1] = -0.01
    with pytest.raises(ValueError, match="Predicted PSF stamps"):
        psf_hellinger_flux_losses(p_neg, q, shape_loss="hellinger")
    p_tiny_neg = p.clone()
    p_tiny_neg[0, 1, 1] = -1e-7
    h2_tiny, _ = psf_hellinger_flux_losses(p_tiny_neg, q, shape_loss="hellinger")
    assert float(h2_tiny.item()) == pytest.approx(expected_h2, abs=1e-5)

    # 2. All 4 shape losses: zero-flux prediction -> exact 0.0 gradient, and high-contrast flux_logit isolation <= 1e-6 * max|g_img|
    target_2x2 = torch.tensor([[[0.70, 0.15], [0.10, 0.05]]], dtype=torch.float32)
    for loss_name in PSF_SHAPE_LOSS_CHOICES:
        # Zero-flux and positive sub-eps flux gradients == 0.0 exactly (exercises _UnitSumNormalize.backward flux <= eps guard)
        pred_zero = torch.zeros_like(target_2x2, requires_grad=True)
        shape_z, _ = psf_hellinger_flux_losses(pred_zero, target_2x2, shape_loss=loss_name)
        shape_z.backward()
        assert pred_zero.grad is not None
        assert torch.equal(pred_zero.grad, torch.zeros_like(pred_zero))

        pred_sub_eps = torch.full_like(target_2x2, 1e-20, requires_grad=True)
        shape_sub, _ = psf_hellinger_flux_losses(pred_sub_eps, target_2x2, shape_loss=loss_name)
        shape_sub.backward()
        assert pred_sub_eps.grad is not None
        assert torch.equal(pred_sub_eps.grad, torch.zeros_like(pred_sub_eps))

        # High-contrast [0.0, -40.0, -2.0, -5.0] spatial softmax * sigmoid(flux_logit)
        img_logits = torch.tensor([[0.0, -40.0, -2.0, -5.0]], dtype=torch.float32, requires_grad=True)
        flux_logit = torch.tensor([[0.3]], dtype=torch.float32, requires_grad=True)
        pred_stamp = (psf_spatial_softmax(img_logits) * flux_logit.sigmoid()).reshape(1, 2, 2)
        shape_hc, _ = psf_hellinger_flux_losses(pred_stamp, target_2x2, shape_loss=loss_name)
        shape_hc.backward()
        assert img_logits.grad is not None and flux_logit.grad is not None
        g_img_max = float(img_logits.grad.abs().max().item())
        g_flux_abs = float(flux_logit.grad.abs().max().item())
        assert g_img_max > 0.0
        assert g_flux_abs <= 1e-6 * g_img_max, f"{loss_name}: g_flux={g_flux_abs} vs g_img_max={g_img_max}"

    # 3. Mixed 4D [B=2, Q=2, S=4, S=4] batch in normalize_psf_stamps normalizes each cube independently
    n_frames = 100
    cube_1x = torch.full((2, 4, 4), 0.90 / 16.0, dtype=torch.float32)  # sum == 0.90 (already step-averaged)
    cube_summed = torch.full((2, 4, 4), (0.85 * n_frames) / 16.0, dtype=torch.float32)  # sum == 85.0
    mixed = torch.stack([cube_1x, cube_summed], dim=0)
    normed = normalize_psf_stamps(mixed, n_frames)
    torch.testing.assert_close(normed[0], cube_1x, atol=0.0, rtol=0.0)
    torch.testing.assert_close(normed[1], cube_summed / float(n_frames), atol=1e-6, rtol=1e-6)

    # 4. TF32-free veran_parity_regularizers: identical modes across 2 field stars -> exact 0.0 loss & 0.0 grad
    orig_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        base_z = torch.randn((1, 1, 4, 27), dtype=torch.float32)
        base_f = torch.randn((1, 1, 4, 64), dtype=torch.float32)
        z_dup = base_z.expand(1, 2, 4, 27).clone().detach().requires_grad_(True)
        f_dup = base_f.expand(1, 2, 4, 64).clone().detach().requires_grad_(True)
        parity_aux = {
            "on_axis_phase": None,
            "on_axis_batch_idx": None,
            "unique_xy": torch.tensor([[[0.0, 0.0], [5.0, -3.0]]], dtype=torch.float32),
            "z_coeffs": z_dup,
            "fourier_modes": f_dup,
        }
        _, fov_loss = veran_parity_regularizers(
            parity_aux, torch.zeros((1, 4, 8, 8)), torch.ones((8, 8))
        )
        assert float(fov_loss.item()) == 0.0
        fov_loss.backward()
        assert z_dup.grad is not None and f_dup.grad is not None
        assert torch.equal(z_dup.grad, torch.zeros_like(z_dup))
        assert torch.equal(f_dup.grad, torch.zeros_like(f_dup))
    finally:
        torch.set_float32_matmul_precision(orig_prec)


def test_group3_2_on_axis_consistency_query_shape_guard_and_shape_loss_forwarding() -> None:
    """on_axis_consistency rejects mismatched outputs['psf'].shape[:2] != queries.shape[:2] and forwards shape_loss."""
    from ultimate_project.training.psfr_losses import PSF_SHAPE_LOSS_CHOICES, psf_hellinger_flux_losses

    torch.manual_seed(32)
    cfg = _mini_config(
        frame_size=28, patch_grid=4, modes=6, command_tokens=2, dim=16, heads=2,
        encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=8, fft_size=32,
    )
    pupil = torch.ones((16, 16))
    model = PSFReconstructionTransformer(pupil, cfg)
    frames = torch.rand((1, 2, 28, 28))
    cmds = torch.randn((1, 2, 6))
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [4.0, -2.0, 2200.0]]])  # [1, 2, 3]
    outputs = model(frames, cmds, queries)

    # Mismatched query count [1, 4, 3] vs outputs["psf"] [1, 2, 8, 8] raises ValueError
    mismatched_q = queries.repeat(1, 2, 1)
    with pytest.raises(ValueError, match="leading shape"):
        model.on_axis_consistency(outputs, mismatched_q)

    # Each shape_loss choice propagates cleanly under detach_propagated=True and False
    with torch.no_grad():
        prop_ref = integrated_on_axis_psf(
            outputs["phase_j_rad"][:1], model.pupil, queries[0, :1, 2], model.cfg
        )
    seen_losses: dict[str, float] = {}
    for loss_name in PSF_SHAPE_LOSS_CHOICES:
        model.zero_grad(set_to_none=True)
        out_det = model(frames, cmds, queries)
        lc_det = model.on_axis_consistency(out_det, queries, detach_propagated=True, shape_loss=loss_name)
        s_ref, f_ref = psf_hellinger_flux_losses(out_det["psf"][0:1, 0:1], prop_ref[:, None], shape_loss=loss_name)
        torch.testing.assert_close(lc_det, s_ref + f_ref, atol=1e-6, rtol=1e-6)
        seen_losses[loss_name] = float(lc_det.item())
        lc_det.backward()
        assert model.phase_decoder.phase_head.weight.grad is None

        model.zero_grad(set_to_none=True)
        out_att = model(frames, cmds, queries)
        lc_att = model.on_axis_consistency(out_att, queries, detach_propagated=False, shape_loss=loss_name)
        lc_att.backward()
        assert model.phase_decoder.phase_head.weight.grad is not None
        assert float(model.phase_decoder.phase_head.weight.grad.abs().max().item()) > 0.0

    # Non-Hellinger losses produce distinct values from Hellinger
    assert not math.isclose(seen_losses["mse"], seen_losses["hellinger"], rel_tol=1e-3)


def test_group3_3_wind_tube_offset_boundary_isolation_telemetry_bounds_and_time_ticks(
    tmp_path: Path,
) -> None:
    """Randomized wind-tube phase offsets, +-2 frame boundary target exclusion, validate_readings [0, T-1], and required time_ticks."""
    import numpy as np
    from ultimate_project.data.specula import validate_command_timestamps
    from ultimate_project.models.psfr import validate_readings
    from ultimate_project.models.psfr_pretrain import sample_wind_tubes

    # 1. Wind tubes: L=17 > 4 at v_max=15 m/s, pitch=0.24757 m, cadence=0.002 s, T=100
    active = torch.arange(100, dtype=torch.long)
    pitch_m = 7.92223 / 32.0
    cadence_s = 0.002
    wind = torch.tensor([15.0], dtype=torch.float32)  # L = floor(2*0.24757/(0.002*15) + 0.5) = 17
    first_flips: set[int] = set()
    for seed in range(25):
        gen = torch.Generator(device="cpu").manual_seed(1000 + seed)
        mask = sample_wind_tubes(
            active, time=100, wind_mps=wind, pitch_m=pitch_m, cadence_s=cadence_s,
            mask_fraction=0.75, max_targets=64, generator=gen,
        )
        assert int(mask.tube_frames.item()) == 17
        vis = mask.visible[0]  # [100, 25]
        # Locate first frame t >= 1 where visible set changes
        diffs = (vis[1:] != vis[:-1]).any(dim=-1).nonzero(as_tuple=False).flatten()
        assert diffs.numel() > 0
        first_flips.add(int(diffs[0].item()) + 1)

        # Zero sampled spot targets have the same subaperture visible within +-2 frames
        vis_lookup = torch.zeros((100, 100), dtype=torch.bool)
        vis_lookup.scatter_(1, vis, True)
        for tf, tp in zip(mask.target_frames[0].tolist(), mask.target_patches[0].tolist()):
            lo, hi = max(0, tf - 2), min(99, tf + 2)
            assert not bool(vis_lookup[lo : hi + 1, tp].any().item()), (
                f"Target (t={tf}, patch={tp}) leaked into visible window [{lo}, {hi}]"
            )
    # Segment flip frames vary across multiple offsets rather than locking to 17
    assert len(first_flips) >= 5 and any(f != 17 for f in first_flips)

    # Zero wind -> single constant tube spanning full exposure T with zero internal flips
    mask_zero = sample_wind_tubes(
        active, time=20, wind_mps=torch.tensor([0.0]), pitch_m=pitch_m, cadence_s=cadence_s,
        mask_fraction=0.75, max_targets=16, generator=torch.Generator(device="cpu").manual_seed(7),
    )
    assert int(mask_zero.tube_frames.item()) == 20
    assert torch.equal(mask_zero.visible[0, 1:], mask_zero.visible[0, :-1])

    # 2. validate_readings enforces 0 <= frame_positions <= T - 1
    frames_t5 = torch.zeros((2, 5, 28, 28))
    vals_ok = torch.zeros((2, 2, 3))
    validate_readings(vals_ok, torch.tensor([[0.0, 4.0], [1.25, 3.75]]), frames_t5, 3)
    with pytest.raises(ValueError, match=r"\[0, 4\]"):
        validate_readings(vals_ok, torch.tensor([[-0.01, 2.0], [0.5, 1.5]]), frames_t5, 3)
    with pytest.raises(ValueError, match=r"\[0, 4\]"):
        validate_readings(vals_ok, torch.tensor([[0.0, 4.01], [0.5, 1.5]]), frames_t5, 3)

    # 3. Missing time_ticks.npy when dm_command_time_ticks.npy exists raises ValueError
    exp_no_ticks = tmp_path / "exp_missing_ticks"
    exp_no_ticks.mkdir()
    step_ns = int(round(cadence_s * 1e9))
    np.save(exp_no_ticks / "dm_command_time_ticks.npy", np.arange(4, dtype=np.int64) * step_ns)
    with pytest.raises(ValueError, match="time_ticks.npy"):
        validate_command_timestamps(exp_no_ticks, frames=4, cadence_s=cadence_s, delay_steps=1)


def test_group4_1_subpixel_strehl_fwhm_and_parseval_ee50_invariants() -> None:
    """Sub-pixel Airy/Gaussian/Moffat-halo Strehl, FWHM, total-starlight EE50, IRCS DL ref, warnings, and device parity."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import j0, j1
    from ultimate_project.evaluation.psfr_eval import (
        PolychromaticDLReference,
        analytical_pixel_scale_mas,
        build_stamp_grid_geometry,
        evaluate_psf_stamp_batch,
    )
    from ultimate_project.optics import (
        SUBARU_DIAMETER_M,
        canonical_j_filter,
        generate_subaru_pupil,
        integrated_polychromatic_on_axis_psf,
    )
    from ultimate_project.optics.propagation import calibrated_amplitude

    # Derive exact analytical Airy FWHM and EE50 directly from Bessel roots
    v_fwhm = float(brentq(lambda v: (2.0 * j1(v) / v) ** 2 - 0.5, 0.1, 3.8))
    airy_fwhm_ld = 2.0 * v_fwhm / math.pi  # ~1.028994 lam/D
    v_ee50 = float(brentq(lambda v: 1.0 - j0(v) ** 2 - j1(v) ** 2 - 0.5, 0.1, 3.8))
    airy_ee50_ld = v_ee50 / math.pi  # ~0.534832 lam/D

    s_side, n_pupil, n_fft = 128, 256, 512
    coords_p = ((torch.arange(n_pupil, dtype=torch.float64) + 0.5) - 0.5 * n_pupil) / (0.5 * n_pupil)
    yy_p, xx_p = torch.meshgrid(coords_p, coords_p, indexing="ij")
    circ = ((xx_p.square() + yy_p.square()) <= 1.0).to(torch.float64)
    cfg = types.SimpleNamespace(fft_size=n_fft, stamp=s_side, frame_chunk=1, ref_nm=1250.0)
    px_nyq = analytical_pixel_scale_mas(1250.0, pupil_diameter_px=n_pupil, fft_size=n_fft, diameter_m=SUBARU_DIAMETER_M)
    lam_d_mas = (1250e-9 / SUBARU_DIAMETER_M) * (180.0 * 3600.0 * 1000.0 / math.pi)
    geom_nyq = build_stamp_grid_geometry(s_side, pupil_diameter_px=n_pupil, fft_size=n_fft)

    cols_p = torch.arange(n_pupil, dtype=torch.float64)
    rows_p = torch.arange(n_pupil, dtype=torch.float64)
    shifts = [(0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.5, 0.5), (0.37, 0.81)]

    # 1. Sub-pixel shifted Airy at Nyquist (16.27 mas/px): Strehl == 1.00 +- 0.015, FWHM & EE50 within <= 4%
    airy_stamps = torch.stack(
        [
            integrated_on_axis_psf(
                ((2.0 * math.pi / n_fft) * (sy * rows_p[:, None] + sx * cols_p[None, :]))[None, None],
                circ,
                torch.tensor([1250.0], dtype=torch.float64),
                cfg,
            )[0]
            for sy, sx in shifts
        ],
        dim=0,
    )
    res_airy = evaluate_psf_stamp_batch(
        airy_stamps, airy_stamps, pixel_scales_mas=px_nyq, geometry=geom_nyq, pupil=circ
    )
    exp_airy_fwhm = airy_fwhm_ld * lam_d_mas
    exp_airy_ee50 = airy_ee50_ld * lam_d_mas
    for i in range(len(shifts)):
        assert abs(float(res_airy["strehl_pred"][i]) - 1.0) <= 0.015
        assert abs(float(res_airy["fwhm_pred_mas"][i]) - exp_airy_fwhm) / exp_airy_fwhm <= 0.04
        assert abs(float(res_airy["ee50_pred_mas"][i]) - exp_airy_ee50) / exp_airy_ee50 <= 0.04

    # Omitting both pupil and dl_peaks emits a UserWarning (filled-circle fallback biases obstructed pupils like Subaru)
    with pytest.warns(UserWarning, match="filled circular"):
        evaluate_psf_stamp_batch(airy_stamps[:1], airy_stamps[:1], pixel_scales_mas=px_nyq, geometry=geom_nyq)

    # 2. Undersampled IRCS 52.77 mas/px polychromatic J (pixel_integration=True) paired with PolychromaticDLReference:
    #    pixel-phase-matched DL reference keeps Strehl, fwhm_over_dl, and ee50_over_dl == 1.00 +- 0.015 across ALL shifts,
    #    with continuous non-collapsed EE50 (no 0.04 mas collapse).
    subaru64 = calibrated_amplitude(generate_subaru_pupil(64)).to(torch.float32)
    cfg64 = types.SimpleNamespace(fft_size=128, stamp=64, frame_chunk=1, ref_nm=1250.0)
    sf_ircs = canonical_j_filter(5, pixel_scale_mas=52.77, pixel_integration=True)
    ref_px_ircs = analytical_pixel_scale_mas(sf_ircs.effective_wavelength_nm, pupil_diameter_px=64, fft_size=128)
    geom_ircs = build_stamp_grid_geometry(
        64,
        pupil_diameter_px=64,
        fft_size=128,
        patch_grid=8,
        scale_lam_d_per_px=(52.77 / ref_px_ircs) * (64.0 / 128.0),
    )
    dl_ref_ircs = PolychromaticDLReference(
        subaru64, sf_ircs, cfg64, geom=geom_ircs, pixel_scale_mas=52.77, device="cpu"
    )
    assert dl_ref_ircs.undersampled is True
    assert dl_ref_ircs._lut_2d_table is not None and dl_ref_ircs._lut_2d_table.shape == (17, 17, 3)
    assert dl_ref_ircs._lut_2d_lookup_table is not None and dl_ref_ircs._lut_2d_lookup_table.shape == (65, 65, 3)
    assert np.array_equal(dl_ref_ircs._lut_2d_lookup_table[::4, ::4], dl_ref_ircs._lut_2d_table)
    sf_nyq_j = canonical_j_filter(5)
    geom_nyq64 = build_stamp_grid_geometry(64, pupil_diameter_px=64, fft_size=128, patch_grid=8)
    dl_ref_nyq = PolychromaticDLReference(
        subaru64, sf_nyq_j, cfg64, geom=geom_nyq64, pixel_scale_mas=ref_px_ircs, device="cpu"
    )
    assert dl_ref_nyq.undersampled is False
    assert dl_ref_nyq._lut_2d_table is None

    yy64, xx64 = torch.meshgrid(
        torch.arange(64, dtype=torch.float64) - 32.0,
        torch.arange(64, dtype=torch.float64) - 32.0,
        indexing="ij",
    )
    gamma_ref_ircs = 52.77 / analytical_pixel_scale_mas(1250.0, pupil_diameter_px=64, fft_size=128)
    g_per_px_ircs = (2.0 * math.pi * gamma_ref_ircs) / 128.0
    orig_render_ircs = dl_ref_ircs.render
    for sy, sx in (*shifts, (0.30, 0.0), (2.37, -1.81), (0.46875, 0.46875), (2.46875, -1.53125)):
        ph_t = ((g_per_px_ircs * sy) * yy64 + (g_per_px_ircs * sx) * xx64).to(torch.float32)[None, None]
        st_ircs = integrated_polychromatic_on_axis_psf(ph_t, subaru64, sf_ircs, cfg64)[0]
        render_calls = [0]

        def _spy_render_int(*args: object, **kwargs: object) -> torch.Tensor:
            render_calls[0] += 1
            return orig_render_ircs(*args, **kwargs)  # type: ignore[arg-type]

        dl_ref_ircs.render = _spy_render_int  # type: ignore[method-assign]
        try:
            dl_p, dl_fw, dl_ee = dl_ref_ircs.reference_for_stamp(st_ircs)
        finally:
            dl_ref_ircs.render = orig_render_ircs  # type: ignore[method-assign]
        assert render_calls[0] == 0, f"Expected zero render() calls for interior shift ({sy}, {sx})"

        # Verify 2D bilinear LUT matches direct render(dy_est, dx_est) within rtol <= 2e-3
        dy_e, dx_e = dl_ref_ircs.estimate_shift_px(st_ircs)
        direct_st = dl_ref_ircs.render(dy_e, dx_e)
        direct_m = evaluate_psf_stamp_batch(
            direct_st, direct_st, pixel_scales_mas=52.77, geometry=geom_ircs, dl_peaks=1.0
        )
        assert math.isclose(dl_p, max(float(direct_m["strehl_pred"]), 1e-12), rel_tol=2e-3)
        assert math.isclose(dl_fw, float(direct_m["fwhm_pred_mas"]), rel_tol=2e-3)
        assert math.isclose(dl_ee, float(direct_m["ee50_pred_mas"]), rel_tol=2e-3)

        ev_ircs = evaluate_psf_stamp_batch(
            st_ircs, st_ircs, pixel_scales_mas=52.77, geometry=geom_ircs, dl_peaks=dl_p
        )
        assert abs(float(ev_ircs["strehl_pred"]) - 1.0) <= 0.015, f"shift=({sy},{sx})"
        assert abs(float(ev_ircs["fwhm_pred_mas"]) / dl_fw - 1.0) <= 0.015, f"shift=({sy},{sx})"
        assert abs(float(ev_ircs["ee50_pred_mas"]) / dl_ee - 1.0) <= 0.015, f"shift=({sy},{sx})"
        assert float(ev_ircs["ee50_pred_mas"]) >= 20.0

    # Near-border shift (> stamp // 4 = 16 px on 64x64) falls back cleanly to direct render(dy, dx)
    edge_st_ircs = dl_ref_ircs.render(20.0, -18.0)
    edge_calls = [0]

    def _spy_render_edge(*args: object, **kwargs: object) -> torch.Tensor:
        edge_calls[0] += 1
        return orig_render_ircs(*args, **kwargs)  # type: ignore[arg-type]

    dl_ref_ircs.render = _spy_render_edge  # type: ignore[method-assign]
    try:
        dl_p_e, dl_fw_e, dl_ee_e = dl_ref_ircs.reference_for_stamp(edge_st_ircs)
    finally:
        dl_ref_ircs.render = orig_render_ircs  # type: ignore[method-assign]
    assert edge_calls[0] == 1
    ev_edge_ircs = evaluate_psf_stamp_batch(
        edge_st_ircs, edge_st_ircs, pixel_scales_mas=52.77, geometry=geom_ircs, dl_peaks=dl_p_e
    )
    assert abs(float(ev_edge_ircs["strehl_pred"]) - 1.0) <= 0.015
    assert abs(float(ev_edge_ircs["fwhm_pred_mas"]) / dl_fw_e - 1.0) <= 0.015
    assert abs(float(ev_edge_ircs["ee50_pred_mas"]) / dl_ee_e - 1.0) <= 0.015

    # 3. Sub-pixel shifted Nyquist 2D Gaussian (sigma >= 1.2 px): FWHM & EE50 match analytical within <= 4%
    xs_g = torch.arange(s_side, dtype=torch.float64) - float(s_side // 2)
    ys_g = torch.arange(s_side, dtype=torch.float64) - float(s_side // 2)
    for sig_px in (2.5, 1.2):
        g_batch = torch.stack(
            [
                torch.exp(-0.5 * ((xs_g[None, :] - sx).square() + (ys_g[:, None] - sy).square()) / (sig_px**2))
                / (2.0 * math.pi * (sig_px**2))
                for sy, sx in shifts
            ],
            dim=0,
        )
        res_g = evaluate_psf_stamp_batch(g_batch, g_batch, pixel_scales_mas=px_nyq, geometry=geom_nyq, dl_peaks=1.0)
        exp_fw = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sig_px * px_nyq
        exp_ee = math.sqrt(2.0 * math.log(2.0)) * sig_px * px_nyq
        for i in range(len(shifts)):
            assert abs(float(res_g["fwhm_pred_mas"][i]) - exp_fw) / exp_fw <= 0.04
            assert abs(float(res_g["ee50_pred_mas"][i]) - exp_ee) / exp_ee <= 0.04

    # 4. 512x512 unit-flux core + 1.0" Moffat (beta=11/6) halo cropped to 128x128 (F_crop ~ 0.70..0.76)
    xs512 = np.arange(512, dtype=np.float64) - 256.0
    r512_mas = np.hypot(xs512[None, :], xs512[:, None]) * px_nyq
    beta = 11.0 / 6.0
    alpha_m = 500.0 / math.sqrt(2.0 ** (1.0 / beta) - 1.0)
    halo_512 = (1.0 + (r512_mas / alpha_m) ** 2) ** (-beta)
    halo_512 /= halo_512.sum()
    core_512 = np.exp(-0.5 * (r512_mas / 25.0) ** 2)
    core_512 /= core_512.sum()
    psf_512 = 0.25 * core_512 + 0.75 * halo_512
    ord512 = np.argsort(r512_mas.reshape(-1))
    cdf512 = np.cumsum(psf_512.reshape(-1)[ord512])
    true_ee50_512 = float(r512_mas.reshape(-1)[ord512][int(np.searchsorted(cdf512, 0.50))])
    c0 = (512 - s_side) // 2
    crop_halo = psf_512[c0 : c0 + s_side, c0 : c0 + s_side]
    assert 0.65 <= float(crop_halo.sum()) <= 0.80
    res_halo = evaluate_psf_stamp_batch(
        crop_halo[None], crop_halo[None], pixel_scales_mas=px_nyq, geometry=geom_nyq, pupil=circ
    )
    assert abs(float(res_halo["ee50_pred_mas"][0]) - true_ee50_512) / true_ee50_512 <= 0.03

    # 5. Open-loop F_crop = 0.35 < 0.50 returns NaN for EE50
    low_flux_stamp = crop_halo * (0.35 / float(crop_halo.sum()))
    res_low = evaluate_psf_stamp_batch(
        low_flux_stamp[None], low_flux_stamp[None], pixel_scales_mas=px_nyq, geometry=geom_nyq, pupil=circ
    )
    assert math.isnan(float(res_low["ee50_pred_mas"][0]))
    assert math.isnan(float(res_low["ee50_true_mas"][0]))
    assert math.isnan(float(res_low["ee50_abs_error_mas"][0]))

    # 6. Super-diffraction pixel_softmax spike reports unclamped strehl_pred > 1.0
    spike = np.zeros((1, s_side, s_side), dtype=np.float64)
    spike[0, s_side // 2, s_side // 2] = 0.90  # > dl_peak (~0.196)
    res_spike = evaluate_psf_stamp_batch(
        spike, airy_stamps[:1].numpy(), pixel_scales_mas=px_nyq, geometry=geom_nyq, pupil=circ
    )
    assert float(res_spike["strehl_pred"][0]) > 4.0

    # 7. Device parity across CPU, MPS (routed to CPU float64), and CUDA (when available)
    ref_cpu = evaluate_psf_stamp_batch(
        airy_stamps, airy_stamps, pixel_scales_mas=px_nyq, geometry=geom_nyq, pupil=circ, device="cpu"
    )
    for dev_name in _available_devices():
        if dev_name == "cpu":
            continue
        out_dev = evaluate_psf_stamp_batch(
            airy_stamps.float().to(dev_name),
            airy_stamps.to(dev_name if dev_name != "mps" else "cpu"),
            pixel_scales_mas=px_nyq,
            geometry=geom_nyq,
            pupil=circ,
            device=dev_name,
        )
        for mk in ("strehl_pred", "strehl_true", "fwhm_pred_mas", "ee50_pred_mas", "hellinger", "mtf_rel_error"):
            np.testing.assert_allclose(out_dev[mk], ref_cpu[mk], rtol=1e-6, atol=1e-6)
        if dev_name == "cuda":
            out_cuda64 = evaluate_psf_stamp_batch(
                airy_stamps.to("cuda"),
                airy_stamps.to("cuda"),
                pixel_scales_mas=px_nyq,
                geometry=geom_nyq,
                pupil=circ,
                device="cuda",
            )
            for mk in ("strehl_pred", "strehl_true", "fwhm_pred_mas", "ee50_pred_mas"):
                np.testing.assert_allclose(out_cuda64[mk], ref_cpu[mk], rtol=1e-11, atol=1e-11)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Sampling-theorem aliasing limit: without a pixel-phase-matched DL reference, "
        "a single pixel-integrated IRCS 52.77 mas/px (1.62 lam/D/px) stamp shifted by (0.5, 0.5) px "
        "cannot invert aliasing (raw Strehl drops to ~0.45, FWHM +35%, EE50 +89%)."
    ),
)
def test_group4_1_undersampled_ircs_unreferenced_aliasing_xfail() -> None:
    """Record the unreferenced IRCS (52.77 mas/px, 1.62 lam/D/px) (0.5, 0.5) px aliasing boundary."""
    from ultimate_project.evaluation.psfr_eval import (
        analytical_pixel_scale_mas,
        build_stamp_grid_geometry,
        evaluate_psf_stamp_batch,
    )
    from ultimate_project.optics import (
        canonical_j_filter,
        generate_subaru_pupil,
        integrated_polychromatic_on_axis_psf,
    )
    from ultimate_project.optics.propagation import calibrated_amplitude

    subaru64 = calibrated_amplitude(generate_subaru_pupil(64)).to(torch.float32)
    cfg64 = types.SimpleNamespace(fft_size=128, stamp=64, frame_chunk=1, ref_nm=1250.0)
    sf_ircs = canonical_j_filter(5, pixel_scale_mas=52.77, pixel_integration=True)
    ref_px_ircs = analytical_pixel_scale_mas(sf_ircs.effective_wavelength_nm, pupil_diameter_px=64, fft_size=128)
    geom_ircs = build_stamp_grid_geometry(
        64,
        pupil_diameter_px=64,
        fft_size=128,
        patch_grid=8,
        scale_lam_d_per_px=(52.77 / ref_px_ircs) * (64.0 / 128.0),
    )
    yy64, xx64 = torch.meshgrid(
        torch.arange(64, dtype=torch.float64) - 32.0,
        torch.arange(64, dtype=torch.float64) - 32.0,
        indexing="ij",
    )
    gamma_ref = 52.77 / analytical_pixel_scale_mas(1250.0, pupil_diameter_px=64, fft_size=128)
    g_per_px = (2.0 * math.pi * gamma_ref) / 128.0
    st0 = integrated_polychromatic_on_axis_psf(torch.zeros((1, 1, 64, 64)), subaru64, sf_ircs, cfg64)[0]
    ph_half = ((0.5 * g_per_px) * yy64 + (0.5 * g_per_px) * xx64).to(torch.float32)[None, None]
    st_half = integrated_polychromatic_on_axis_psf(ph_half, subaru64, sf_ircs, cfg64)[0]
    ev_raw = evaluate_psf_stamp_batch(
        st_half, st_half, pixel_scales_mas=52.77, geometry=geom_ircs, dl_peaks=float(st0.max().item())
    )
    assert abs(float(ev_raw["strehl_pred"]) - 1.0) <= 0.015


def test_group4_2_widefield_eval_strehl_fwhm_ee50_split_guard_and_veran_only_poly(
    tmp_path: Path,
) -> None:
    """psfr eval enforces validate_disjoint_exposure_splits, reports wide-field Strehl/FWHM/EE50, and restricts poly to veran_otf."""
    import json
    from types import SimpleNamespace
    import numpy as np
    from ultimate_project.evaluation.psfr_eval import evaluate_phase_window, run_psfr_eval
    from ultimate_project.training.psfr_runners import run_psfr_train

    # 1. evaluate_phase_window ignores <= 1e-6 dust pixels
    p_clean = np.ones((8, 8), dtype=np.float32)
    p_clean[0, 0] = 0.0
    p_dust = p_clean.copy()
    p_dust[0, 0] = 2.27e-13
    ph_t = np.zeros((2, 8, 8), dtype=np.float32)
    ph_p = np.zeros((2, 8, 8), dtype=np.float32)
    ph_p[:, 0, 0] = 1e6  # huge error only on blocked dust pixel
    res_ph = evaluate_phase_window(ph_p, ph_t, p_dust)
    assert res_ph["phase_rms_rad"] == pytest.approx(0.0, abs=1e-12)

    # 2. Overlapping --train-manifest (shared run_id) raises ValueError fail-fast in psfr eval
    pupil = torch.zeros((256, 256), dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    _write_mini_supervised_specula_exposure(
        tmp_path / "tr_0", pupil, seed=8100, run_id="shared_run_99", with_probe=False
    )
    _write_mini_supervised_specula_exposure(
        tmp_path / "va_overlap", pupil, seed=8101, run_id="shared_run_99", with_probe=False
    )
    _write_mini_supervised_specula_exposure(
        tmp_path / "va_clean", pupil, seed=8102, run_id="val_run_100", with_probe=False
    )
    tr_csv = tmp_path / "train.csv"
    va_bad_csv = tmp_path / "val_overlap.csv"
    va_ok_csv = tmp_path / "val_clean.csv"
    tr_csv.write_text("exposure_dir\ntr_0\n", encoding="utf-8")
    va_bad_csv.write_text("exposure_dir\nva_overlap\n", encoding="utf-8")
    va_ok_csv.write_text("exposure_dir\nva_clean\n", encoding="utf-8")

    with pytest.raises(ValueError, match="run_id"):
        run_psfr_eval(
            SimpleNamespace(
                manifest=va_bad_csv,
                checkpoint=None,
                output_dir=tmp_path / "eval_bad",
                train_manifest=tr_csv,
                baseline_cache=None,
                check_gt_propagation=True,
                save_predictions=False,
                query_chunk=8,
                frame_chunk=2,
                device="cpu",
            )
        )

    # 3. Disjoint eval for pixel_softmax (omits polychromatic_on_axis) vs veran_otf (includes it + IRCS undersampled flag),
    #    both reporting wide-field J/K strehl_pred, fwhm_pred_mas, ee50_pred_mas, ee50_valid_fraction
    ircs_curve = tmp_path / "IRCS_J52.npz"
    np.savez(
        ircs_curve,
        wavelengths_nm=np.linspace(1170.0, 1330.0, 5, dtype=np.float64),
        throughput=np.ones(5, dtype=np.float64),
        pixel_scale_mas=np.array(52.77, dtype=np.float64),
        name=np.array("IRCS_J52"),
    )
    eval_dev = str(_best_test_device())
    for head in ("pixel_softmax", "veran_otf"):
        ckpt = tmp_path / f"ckpt_{head}.pt"
        run_psfr_train(
            SimpleNamespace(
                manifest=tr_csv,
                val_manifest=None,
                checkpoint=ckpt,
                no_probes=True,
                psf_head=head,
                dim=16,
                decoder_dim=16,
                heads=2,
                encoder_pairs=1,
                phase_depth=1,
                psf_depth=1,
                frame_chunk=2,
                grad_accum=1,
                max_steps=1,
                device=eval_dev,
                seed=42,
            )
        )
        out_dir = tmp_path / f"eval_{head}"
        summary = run_psfr_eval(
            SimpleNamespace(
                manifest=va_ok_csv,
                checkpoint=ckpt,
                output_dir=out_dir,
                train_manifest=tr_csv,
                baseline_cache=None,
                check_gt_propagation=True,
                save_predictions=False,
                filter_curve=[str(ircs_curve)] if head == "veran_otf" else None,
                query_chunk=8,
                frame_chunk=2,
                device=eval_dev,
            )
        )
        on_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        for band in ("J", "K"):
            bsec = on_disk["model"]["psf"]["by_band"][band]
            for k in ("strehl_pred", "strehl_true", "strehl_abs_error", "fwhm_pred_mas", "fwhm_true_mas", "ee50_valid_fraction"):
                assert k in bsec and math.isfinite(float(bsec[k]))
        with np.load(out_dir / "metrics.npz", allow_pickle=False) as mz:
            for k in ("model_strehl_pred", "model_fwhm_pred_mas", "model_ee50_pred_mas", "target_strehl", "target_fwhm_mas", "target_ee50_mas"):
                assert k in mz.files
        if head == "pixel_softmax":
            assert "polychromatic_on_axis" not in on_disk
            assert "polychromatic_on_axis" not in on_disk["model"]
        else:
            assert "polychromatic_on_axis" in on_disk
            by_f = on_disk["polychromatic_on_axis"]["by_filter"]
            assert set(by_f.keys()) == {"IRCS_J", "IRCS_H", "IRCS_Kp", "IRCS_J52"}
            assert by_f["IRCS_J"]["undersampled"] is True
            assert by_f["IRCS_H"]["undersampled"] is False
            assert by_f["IRCS_Kp"]["undersampled"] is False
            assert by_f["IRCS_J52"]["undersampled"] is True
            assert math.isfinite(float(by_f["IRCS_J52"]["fwhm_over_dl"]))

    # 4. Wide-field meta.json pixel_scale_mas departing >0.1% from native 0.5*lambda/D raises ValueError fail-fast
    bad_scale_dir = tmp_path / "va_bad_scale"
    _write_mini_supervised_specula_exposure(
        bad_scale_dir, pupil, seed=8103, run_id="val_run_101", with_probe=False
    )
    meta_path = bad_scale_dir / "meta.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["pixel_scale_mas"] = {"J": 20.57, "K": 28.64}
    meta_path.write_text(json.dumps(meta_obj), encoding="utf-8")
    va_bad_scale_csv = tmp_path / "val_bad_scale.csv"
    va_bad_scale_csv.write_text("exposure_dir\nva_bad_scale\n", encoding="utf-8")
    with pytest.raises(ValueError, match="departs by >0.1% from native"):
        run_psfr_eval(
            SimpleNamespace(
                manifest=va_bad_scale_csv,
                checkpoint=None,
                output_dir=tmp_path / "eval_bad_scale",
                train_manifest=None,
                baseline_cache=None,
                check_gt_propagation=True,
                save_predictions=False,
                query_chunk=8,
                frame_chunk=2,
                device="cpu",
            )
        )


@pytest.mark.parametrize("device", _available_devices())
def test_psfr_lr_range_vref_invariance_and_sobol_sweep_veran_parity(
    tmp_path: Path,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify canonical V_ref bitwise lr-range invariance and zero-extra-pass Veran parity sobol-sweep across devices."""
    import csv
    import json
    from types import SimpleNamespace
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import ultimate_project.training.psfr_sweep as psfr_sweep
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.models.psfr import VeranFieldPSFDecoder
    from ultimate_project.training.psfr_runners import _evaluate_supervised_validation
    from ultimate_project.training.psfr_sweep import run_psfr_lr_range, run_psfr_sobol_sweep

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop sweep tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    exp_root = tmp_path / f"vsw_{device}"
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            exp_root / f"tr_{i}",
            pupil,
            seed=9300 + i,
            run_id=f"vsw_tr_{i}",
            t_steps=2,
            n_fields=18,
            with_probe=False,
        )
    _write_mini_supervised_specula_exposure(
        exp_root / "va_0",
        pupil,
        seed=9400,
        run_id="vsw_va_0",
        t_steps=2,
        n_fields=18,
        with_probe=False,
    )
    train_csv = exp_root / "train.csv"
    val_csv = exp_root / "val.csv"
    train_csv.write_text("exposure_dir\ntr_0\ntr_1\n", encoding="utf-8")
    val_csv.write_text("exposure_dir\nva_0\n", encoding="utf-8")

    # 1. Fail-fast ValueError validation runs BEFORE canonical_vref_only override!
    if device == "cpu":
        for bad_kwargs, err_match in (
            ({"veran_phase_anchor_weight": -0.01}, "veran-phase-anchor-weight"),
            ({"veran_phase_anchor_weight": float("nan")}, "veran-phase-anchor-weight"),
            ({"veran_phase_anchor_weight": True}, "loss weights"),
            ({"veran_fov_smooth_weight": -0.02}, "veran-fov-smooth-weight"),
            ({"veran_fov_smooth_weight": float("inf")}, "veran-fov-smooth-weight"),
            ({"veran_fov_smooth_weight": False}, "loss weights"),
            (
                {
                    "phase_weight": 0.0,
                    "shape_weight": 0.0,
                    "flux_weight": 0.0,
                    "consistency_weight": 0.0,
                    "veran_phase_anchor_weight": 0.05,
                },
                "not all zero",
            ),
            ({"psf_shape_loss": "l1"}, "Unsupported psf-shape-loss"),
        ):
            base_ns = dict(
                manifest=train_csv,
                val_manifest=val_csv,
                objective="supervised",
                psf_head="veran_otf",
                outdir=tmp_path / "bad_lrr",
                device="cpu",
            )
            base_ns.update(bad_kwargs)
            with pytest.raises(ValueError, match=err_match):
                run_psfr_lr_range(SimpleNamespace(**base_ns))
            sobol_ns = {
                **base_ns,
                "outdir": tmp_path / "bad_sob",
                "qr_lr_min": 1e-4,
                "qr_lr_max": 5e-4,
            }
            with pytest.raises(ValueError, match=err_match):
                run_psfr_sobol_sweep(SimpleNamespace(**sobol_ns))

    # 2. Bitwise lr-range invariance (rtol=0, atol=0) on veran_otf across --shape-loss sg_chi2 + custom weights vs hellinger!
    common_lrr = [
        "psfr",
        "lr-range",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--objective",
        "supervised",
        "--psf-head",
        "veran_otf",
        "--dim",
        "16",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--frame-chunk",
        "2",
        "--val-queries",
        "4",
        "--grad-accum",
        "1",
        "--lr-min",
        "5e-5",
        "--lr-max",
        "5e-3",
        "--lr-test-steps",
        "3",
        "--val-every",
        "2",
        "--seed",
        "73",
        "--device",
        device,
    ]
    out_hel = run_psfr_lr_range(
        parse_args(
            common_lrr
            + [
                "--shape-loss",
                "hellinger",
                "--outdir",
                str(tmp_path / f"lrr_hel_{device}"),
            ]
        )
    )
    out_chi2 = run_psfr_lr_range(
        parse_args(
            common_lrr
            + [
                "--shape-loss",
                "sg_chi2",
                "--phase-weight",
                "2.5",
                "--shape-weight",
                "0.3",
                "--flux-weight",
                "4.0",
                "--consistency-weight",
                "0.25",
                "--veran-phase-anchor-weight",
                "0.05",
                "--veran-fov-smooth-weight",
                "0.01",
                "--outdir",
                str(tmp_path / f"lrr_chi2_{device}"),
            ]
        )
    )

    expected_lrr_cols = [
        "step",
        "lr",
        "train_loss",
        "smooth_train_loss",
        "phase_loss",
        "shape_loss",
        "flux_loss",
        "muon_grad_norm",
        "adamw_grad_norm",
        "val_loss",
    ]
    for lrr_dir in (tmp_path / f"lrr_hel_{device}", tmp_path / f"lrr_chi2_{device}"):
        with (lrr_dir / "psfr_lr_range.csv").open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == expected_lrr_cols

    assert len(out_hel["records"]) == len(out_chi2["records"]) == 3
    for idx_s, (r_hel, r_chi2) in enumerate(zip(out_hel["records"], out_chi2["records"], strict=True)):
        for k_num in (
            "lr",
            "train_loss",
            "smooth_train_loss",
            "phase_loss",
            "shape_loss",
            "flux_loss",
            "muon_grad_norm",
            "adamw_grad_norm",
        ):
            np.testing.assert_allclose(
                float(r_chi2[k_num]),
                float(r_hel[k_num]),
                rtol=0.0,
                atol=0.0,
                err_msg=f"step {idx_s} {k_num} differed under --shape-loss sg_chi2 on {device}",
            )
        if r_hel["val_loss"] is None:
            assert r_chi2["val_loss"] is None
        else:
            np.testing.assert_allclose(
                float(r_chi2["val_loss"]),
                float(r_hel["val_loss"]),
                rtol=0.0,
                atol=0.0,
            )
        # Active step objective is canonical unweighted V_ref = L_phase + L_hellinger + L_flux
        assert float(r_hel["train_loss"]) == pytest.approx(
            float(r_hel["phase_loss"]) + float(r_hel["shape_loss"]) + float(r_hel["flux_loss"]),
            rel=1e-6,
            abs=1e-7,
        )

    for s_key in ("lr_low", "lr_high", "anchor_lr"):
        np.testing.assert_allclose(
            float(out_chi2["suggestion"][s_key]),
            float(out_hel["suggestion"][s_key]),
            rtol=0.0,
            atol=0.0,
        )
    np.testing.assert_allclose(
        np.asarray(out_chi2["suggestion"]["test_lrs"], dtype=np.float64),
        np.asarray(out_hel["suggestion"]["test_lrs"], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )
    assert (tmp_path / f"lrr_chi2_{device}" / "psfr_lr_range.csv").read_text(encoding="utf-8") == (
        tmp_path / f"lrr_hel_{device}" / "psfr_lr_range.csv"
    ).read_text(encoding="utf-8")

    # 3. psfr sobol-sweep with Veran parity regularizers: 0 extra decoder passes, IEEE float32 outside autocast,
    #    weighted stepping, trace CSV columns, V_ref validation, and sweep/loss_* TensorBoard scalars!
    decode_calls = 0
    forward_calls = 0
    parity_reg_checks: list[tuple[bool, torch.dtype, torch.dtype]] = []
    orig_decode = VeranFieldPSFDecoder.decode_field_latents
    orig_fwd = VeranFieldPSFDecoder.forward
    orig_parity_reg = psfr_sweep.veran_parity_regularizers

    def _spy_decode(self: VeranFieldPSFDecoder, *a: object, **kw: object) -> object:
        nonlocal decode_calls
        decode_calls += 1
        return orig_decode(self, *a, **kw)  # type: ignore[arg-type]

    def _spy_fwd(self: VeranFieldPSFDecoder, *a: object, **kw: object) -> object:
        nonlocal forward_calls
        forward_calls += 1
        return orig_fwd(self, *a, **kw)  # type: ignore[arg-type]

    def _spy_parity_reg(*a: object, **kw: object):  # type: ignore[no-untyped-def]
        dev_type = device.split(":")[0]
        ac_enabled = bool(torch.is_autocast_enabled(dev_type))
        l_anc, l_fov = orig_parity_reg(*a, **kw)
        parity_reg_checks.append((ac_enabled, l_anc.dtype, l_fov.dtype))
        return l_anc, l_fov

    common_sobol_veran = [
        "psfr",
        "sobol-sweep",
        str(train_csv),
        "--val-manifest",
        str(val_csv),
        "--objective",
        "supervised",
        "--psf-head",
        "veran_otf",
        "--shape-loss",
        "sg_chi2",
        "--dim",
        "16",
        "--decoder-dim",
        "16",
        "--heads",
        "2",
        "--encoder-pairs",
        "1",
        "--phase-depth",
        "1",
        "--psf-depth",
        "1",
        "--frame-chunk",
        "2",
        "--val-queries",
        "4",
        "--grad-accum",
        "1",
        "--qr-draws",
        "4",
        "--sweep-steps",
        "2",
        "--qr-lr-min",
        "5e-4",
        "--qr-lr-max",
        "3e-3",
        "--seed",
        "61",
        "--device",
        device,
    ]

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(VeranFieldPSFDecoder, "decode_field_latents", _spy_decode)
        mp_ctx.setattr(VeranFieldPSFDecoder, "forward", _spy_fwd)
        mp_ctx.setattr(psfr_sweep, "veran_parity_regularizers", _spy_parity_reg)

        no_par_dir = tmp_path / f"sob_nopar_{device}"
        run_psfr_sobol_sweep(
            parse_args(
                common_sobol_veran
                + [
                    "--trial-index",
                    "2",
                    "--veran-phase-anchor-weight",
                    "0.0",
                    "--veran-fov-smooth-weight",
                    "0.0",
                    "--outdir",
                    str(no_par_dir),
                ]
            )
        )
        base_fwd_calls = forward_calls
        base_dec_calls = decode_calls
        assert parity_reg_checks == []

        decode_calls = 0
        forward_calls = 0
        par_dir = tmp_path / f"sob_par_{device}"
        par_tb = tmp_path / f"sob_par_tb_{device}"
        par_summaries = run_psfr_sobol_sweep(
            parse_args(
                common_sobol_veran
                + [
                    "--trial-index",
                    "2",
                    "--veran-phase-anchor-weight",
                    "0.05",
                    "--veran-fov-smooth-weight",
                    "0.01",
                    "--outdir",
                    str(par_dir),
                    "--tb-logdir",
                    str(par_tb),
                ]
            )
        )
        assert forward_calls == base_fwd_calls
        assert decode_calls == base_dec_calls
        assert len(parity_reg_checks) == 2
        for ac_flag, dt_anc, dt_fov in parity_reg_checks:
            assert ac_flag is False
            assert dt_anc == torch.float32
            assert dt_fov == torch.float32

    assert len(par_summaries) == 1 and par_summaries[0]["trial"] == 2
    assert [p.name for p in sorted((par_dir / "trials").glob("*.json"))] == ["trial_0002.json"]
    assert [p.name for p in sorted((par_dir / "traces").glob("*.csv"))] == ["trial_0002.csv"]

    with (no_par_dir / "traces" / "trial_0002.csv").open("r", newline="", encoding="utf-8") as fh:
        nopar_reader = csv.DictReader(fh)
        nopar_cols = list(nopar_reader.fieldnames or [])
        nopar_rows = list(nopar_reader)
    assert "veran_phase_anchor_loss" not in nopar_cols
    assert "veran_fov_smooth_loss" not in nopar_cols

    with (par_dir / "traces" / "trial_0002.csv").open("r", newline="", encoding="utf-8") as fh:
        par_reader = csv.DictReader(fh)
        par_cols = list(par_reader.fieldnames or [])
        par_rows = list(par_reader)
    assert "veran_phase_anchor_loss" in par_cols
    assert "veran_fov_smooth_loss" in par_cols
    assert len(par_rows) == 2
    for row in par_rows:
        lp = float(row["phase_loss"])
        ls = float(row["shape_loss"])
        lf = float(row["flux_loss"])
        la = float(row["veran_phase_anchor_loss"])
        lv = float(row["veran_fov_smooth_loss"])
        assert math.isfinite(la) and la > 0.0
        assert math.isfinite(lv) and lv >= 0.0
        assert float(row["train_loss"]) == pytest.approx(
            lp + ls + lf + 0.05 * la + 0.01 * lv,
            rel=1e-5,
            abs=1e-6,
        )
    assert float(par_rows[0]["train_loss"]) > float(nopar_rows[0]["train_loss"])

    # Verify TensorBoard trial_0002 logs sweep/loss_* including Veran parity scalars + HParams
    ea_par = EventAccumulator(str(par_tb / "trial_0002"), size_guidance={"scalars": 0, "tensors": 0})
    ea_par.Reload()
    assert ea_par.Tags()["histograms"] == []
    tb_scalars = set(ea_par.Tags()["scalars"])
    for tag_name, csv_col in (
        ("sweep/loss_phase", "phase_loss"),
        ("sweep/loss_shape", "shape_loss"),
        ("sweep/loss_flux", "flux_loss"),
        ("sweep/loss_veran_phase_anchor", "veran_phase_anchor_loss"),
        ("sweep/loss_veran_fov_smooth", "veran_fov_smooth_loss"),
    ):
        assert tag_name in tb_scalars, f"Missing {tag_name} on {device}"
        evs = ea_par.Scalars(tag_name)
        assert [e.step for e in evs] == [0, 1]
        for s_i, ev in enumerate(evs):
            assert math.isfinite(ev.value)
            assert ev.value == pytest.approx(float(par_rows[s_i][csv_col]), rel=1e-6, abs=1e-6)

    if device != "cpu":
        return

    # 4. CPU checks: partial parity columns, pixel_softmax suppression, full-sweep vs --trial-index parity, and V_ref ranking!
    anc_only_dir = tmp_path / "sob_anc_only"
    anc_only_tb = tmp_path / "sob_anc_only_tb"
    run_psfr_sobol_sweep(
        parse_args(
            common_sobol_veran
            + [
                "--trial-index",
                "0",
                "--veran-phase-anchor-weight",
                "0.05",
                "--veran-fov-smooth-weight",
                "0.0",
                "--outdir",
                str(anc_only_dir),
                "--tb-logdir",
                str(anc_only_tb),
            ]
        )
    )
    with (anc_only_dir / "traces" / "trial_0000.csv").open("r", newline="", encoding="utf-8") as fh:
        anc_cols = list(csv.DictReader(fh).fieldnames or [])
    assert "veran_phase_anchor_loss" in anc_cols
    assert "veran_fov_smooth_loss" not in anc_cols
    ea_anc = EventAccumulator(str(anc_only_tb / "trial_0000"), size_guidance={"scalars": 0})
    ea_anc.Reload()
    assert "sweep/loss_veran_phase_anchor" in ea_anc.Tags()["scalars"]
    assert "sweep/loss_veran_fov_smooth" not in ea_anc.Tags()["scalars"]

    pix_dir = tmp_path / "sob_pix_ignore_par"
    pix_tb = tmp_path / "sob_pix_ignore_par_tb"
    pix_args = [tok if tok != "veran_otf" else "pixel_softmax" for tok in common_sobol_veran]
    run_psfr_sobol_sweep(
        parse_args(
            pix_args
            + [
                "--trial-index",
                "0",
                "--veran-phase-anchor-weight",
                "0.05",
                "--veran-fov-smooth-weight",
                "0.01",
                "--outdir",
                str(pix_dir),
                "--tb-logdir",
                str(pix_tb),
            ]
        )
    )
    with (pix_dir / "traces" / "trial_0000.csv").open("r", newline="", encoding="utf-8") as fh:
        pix_cols = list(csv.DictReader(fh).fieldnames or [])
    assert "veran_phase_anchor_loss" not in pix_cols
    assert "veran_fov_smooth_loss" not in pix_cols
    ea_pix = EventAccumulator(str(pix_tb / "trial_0000"), size_guidance={"scalars": 0})
    ea_pix.Reload()
    assert "sweep/loss_veran_phase_anchor" not in ea_pix.Tags()["scalars"]
    assert "sweep/loss_veran_fov_smooth" not in ea_pix.Tags()["scalars"]

    # Complete remaining sibling array indices (0, 1, 3) in par_dir, aggregate, and compare against full 4-trial sweep!
    for sib_idx in (0, 1, 3):
        assert (
            cli_main(
                common_sobol_veran
                + [
                    "--trial-index",
                    str(sib_idx),
                    "--veran-phase-anchor-weight",
                    "0.05",
                    "--veran-fov-smooth-weight",
                    "0.01",
                    "--outdir",
                    str(par_dir),
                ]
            )
            == 0
        )
    assert cli_main(["psfr", "sobol-sweep", "--aggregate-only", "--outdir", str(par_dir)]) == 0

    full_par_dir = tmp_path / "sob_par_full_cpu"
    ranked_full = run_psfr_sobol_sweep(
        parse_args(
            common_sobol_veran
            + [
                "--veran-phase-anchor-weight",
                "0.05",
                "--veran-fov-smooth-weight",
                "0.01",
                "--outdir",
                str(full_par_dir),
            ]
        )
    )
    for k in range(4):
        assert json.loads((par_dir / "trials" / f"trial_{k:04d}.json").read_text(encoding="utf-8")) == json.loads(
            (full_par_dir / "trials" / f"trial_{k:04d}.json").read_text(encoding="utf-8")
        )
        assert (par_dir / "traces" / f"trial_{k:04d}.csv").read_text(encoding="utf-8") == (
            full_par_dir / "traces" / f"trial_{k:04d}.csv"
        ).read_text(encoding="utf-8")
    assert (par_dir / "psfr_sobol_summary.csv").read_text(encoding="utf-8") == (
        full_par_dir / "psfr_sobol_summary.csv"
    ).read_text(encoding="utf-8")

    # Verify trials are ranked strictly by unweighted held-out V_ref = L_phase + L_hellinger + L_flux
    non_div_vals = [float(r["val_loss"]) for r in ranked_full if not r["diverged"]]
    assert len(non_div_vals) == 4
    assert non_div_vals == sorted(non_div_vals)

    ctx_check = psfr_sweep._prepare_closedloop_context(
        parse_args(
            common_sobol_veran
            + [
                "--veran-phase-anchor-weight",
                "0.05",
                "--veran-fov-smooth-weight",
                "0.01",
                "--outdir",
                str(tmp_path / "ctx_chk"),
            ]
        ),
        "supervised",
        require_val=True,
        canonical_vref_only=False,
    )
    mdl_chk, _, _, _ = psfr_sweep._instantiate_sweep_model_and_optimizers(
        ctx_check,
        seed=123,
        lr=1e-3,
        beta1=0.9,
        muon_momentum=0.95,
        weight_decay=0.05,
        device=torch.device("cpu"),
        distributed=False,
        local_rank=0,
    )
    sweep_v = psfr_sweep._evaluate_sweep_validation(
        ctx_check,
        mdl_chk,
        seed=123,
        use_bf16=False,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        distributed=False,
    )
    _, direct_vref = _evaluate_supervised_validation(
        mdl_chk,  # type: ignore[arg-type]
        ctx_check["val_records"],
        ctx_check["pupil"],
        ctx_check["names"],
        ctx_check["cfg"].modes,
        cadence_s=ctx_check["cadence_s"],
        command_delay_steps=ctx_check["command_delay_steps"],
        command_mode=ctx_check["command_mode"],
        phase_rms=ctx_check["phase_rms"],
        val_queries=ctx_check["val_queries"],
        query_chunk=ctx_check["query_chunk"],
        device=torch.device("cpu"),
        use_bf16=False,
        rank=0,
        world_size=1,
        distributed=False,
    )
    assert sweep_v is not None
    np.testing.assert_allclose(float(sweep_v), float(direct_vref), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", _available_devices())
def test_veran_coherent_phase_probe_piston_invariance_tensorboard_and_resume(
    tmp_path: Path,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-pass Veran R_coh probe RMS piston invariance (atol=1e-6), TB tags, suptitle, and resume/branch."""
    import hashlib
    import json
    import os
    import signal
    import matplotlib.pyplot as plt
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter
    from ultimate_project.cli import main as cli_main
    from ultimate_project.models.psfr import VeranFieldPSFDecoder
    import ultimate_project.training.psfr_runners as psfr_runners
    import ultimate_project.training.psfr_telemetry as psfr_telemetry
    from ultimate_project.training.psfr_telemetry import (
        MAX_PROBES_DIR_BYTES,
        MAX_PROBE_SNAPSHOT_BYTES,
        SUPERVISED_PROBE_FIGURE_TAG,
        _atomic_save_probe_npz,
        _capture_supervised_probe,
        companion_history_path,
        companion_probes_dir,
        extract_supervised_probe_scalars,
        render_supervised_probe_figure,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for closed-loop Veran telemetry tests")

    # Pupil includes sub-1e-6 dust outside illuminated aperture to verify strict `pupil > 1e-6` support masking!
    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    pupil[20:24, 20:24] = 5e-7
    pupil_np = pupil.numpy()
    illum_mask = pupil_np > 1e-6
    dust_mask = (pupil_np > 0.0) & (~illum_mask)

    probe_exp = tmp_path / f"veran_probe_exp_{device}"
    _write_mini_supervised_specula_exposure(
        probe_exp,
        pupil,
        seed=9501,
        run_id=f"veran_probe_run_{device}",
        t_steps=3,
        n_fields=8,
        with_probe=False,
    )

    cfg_veran = ExposureConfig(
        dim=16,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=3,
        psf_head="veran_otf",
    )
    cfg_pix = ExposureConfig(
        dim=16,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=3,
        psf_head="pixel_softmax",
    )
    dev = torch.device(device)
    torch.manual_seed(2026)
    veran_model = PSFReconstructionTransformer(pupil, cfg_veran).to(dev)
    pix_model = PSFReconstructionTransformer(pupil, cfg_pix).to(dev)

    # 1. Zero extra forward/decode passes across chunked queries + closed-form float64 RMS + piston invariance (atol=1e-6)
    fwd_parity_flags: list[bool] = []
    decode_calls = 0
    captured_oa_phases: list[np.ndarray] = []
    orig_veran_fwd = VeranFieldPSFDecoder.forward
    orig_veran_dec = VeranFieldPSFDecoder.decode_field_latents

    def _spy_veran_fwd(self: VeranFieldPSFDecoder, memory, queries, *, return_parity_aux: bool = False):  # type: ignore[no-untyped-def]
        fwd_parity_flags.append(bool(return_parity_aux))
        out = orig_veran_fwd(self, memory, queries, return_parity_aux=return_parity_aux)
        if return_parity_aux:
            _, aux = out  # type: ignore[misc]
            oa = aux.get("on_axis_phase")
            if oa is not None and oa.numel() > 0:
                captured_oa_phases.append(oa[0].detach().float().cpu().numpy())
        return out

    def _spy_veran_dec(self: VeranFieldPSFDecoder, *a: object, **kw: object) -> object:
        nonlocal decode_calls
        decode_calls += 1
        return orig_veran_dec(self, *a, **kw)  # type: ignore[arg-type]

    # Baseline decode call count when calling psf_decoder without return_parity_aux across 16 queries with query_chunk=4 (4 chunks)
    with torch.inference_mode():
        fr_b, cmd_b, tel_b = psfr_telemetry._load_exposure_inputs(
            probe_exp, pupil_np, [], cfg_veran.modes, 0.002, 1, dev
        )
        _, q_b, _ = psfr_telemetry.exposure_phase_and_psf_queries(
            probe_exp, pupil_np, mode="val", num_fields=8, device=dev, frames_expected=fr_b.shape[1]
        )
        veran_model.eval()
        mem_b = veran_model.encode(fr_b, cmd_b, telemetry=tel_b)
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(VeranFieldPSFDecoder, "decode_field_latents", _spy_veran_dec)
            decode_calls = 0
            for qc in q_b.split(4, dim=1):
                _ = veran_model.psf_decoder(mem_b, qc)
            baseline_chunk_decodes = decode_calls
        veran_model.train()

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(VeranFieldPSFDecoder, "forward", _spy_veran_fwd)
        mp_ctx.setattr(VeranFieldPSFDecoder, "decode_field_latents", _spy_veran_dec)
        decode_calls = 0
        fwd_parity_flags.clear()
        captured_oa_phases.clear()
        veran_probe = _capture_supervised_probe(
            veran_model,
            probe_exp,
            pupil_np,
            [],
            cfg_veran.modes,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode="real",
            step_idx=4,
            epoch_one_based=1,
            lr=1.2e-3,
            schedule_phase="stable",
            device=dev,
            query_chunk=4,
        )
    # 8 fields * 2 bands = 16 queries -> 4 chunks of 4; chunk 0 has (0, 0), so chunks 1..3 run with return_parity_aux=False!
    assert fwd_parity_flags == [True, False, False, False]
    assert decode_calls == baseline_chunk_decodes  # 0 extra decode_field_latents calls!
    assert veran_model.training is True
    assert "veran_phase_rms_rad" in veran_probe
    assert veran_probe["veran_phase_rms_rad"].dtype == np.float32
    assert len(captured_oa_phases) == 1

    # Closed-form float64 piston-removed RMS over `pupil > 1e-6` in 1250 nm rad
    true_phase_disk = np.load(probe_exp / "residual_phase.npy").astype(np.float64)
    oa_np = captured_oa_phases[0].astype(np.float64)
    pred_illum = oa_np[:, illum_mask]
    targ_illum = true_phase_disk[:, illum_mask]
    pred_zero = pred_illum - np.mean(pred_illum, axis=-1, keepdims=True)
    targ_zero = targ_illum - np.mean(targ_illum, axis=-1, keepdims=True)
    closed_form_rms = float(np.mean(np.sqrt(np.mean((pred_zero - targ_zero) ** 2, axis=-1))))
    assert float(veran_probe["veran_phase_rms_rad"]) == pytest.approx(closed_form_rms, rel=0.0, abs=1e-6)

    # Save snapshot via _atomic_save_probe_npz and verify <= 1 MB budget & round-trip scalar extraction
    saved_npz = _atomic_save_probe_npz(tmp_path / f"unit_probes_{device}", 4, veran_probe)
    assert saved_npz.stat().st_size <= MAX_PROBE_SNAPSHOT_BYTES
    with np.load(saved_npz, allow_pickle=False) as loaded_veran_npz:
        assert "veran_phase_rms_rad" in loaded_veran_npz.files
        assert loaded_veran_npz["veran_phase_rms_rad"].dtype == np.float32
        sc_veran = extract_supervised_probe_scalars(loaded_veran_npz)
        assert "probe/veran_phase_rms_rad" in sc_veran
        assert sc_veran["probe/veran_phase_rms_rad"] == pytest.approx(closed_form_rms, rel=0.0, abs=1e-6)
        fignums_before = list(plt.get_fignums())
        fig_v = render_supervised_probe_figure(loaded_veran_npz)
        try:
            assert len(fig_v.axes) == 12  # 2x3 main subplots (6) + 4 colorbars + 2 muted twinx() sample-count overlays
            assert "PSFR Pred Phase (1250 nm, rad)" == fig_v.axes[1].get_title()
            st_v = fig_v._suptitle.get_text()
            assert f" | R_coh RMS={closed_form_rms:.3f} rad" in st_v
        finally:
            plt.close(fig_v)
        assert list(plt.get_fignums()) == fignums_before

    # Piston invariance (atol=1e-6): add arbitrary per-frame spatial piston offsets on pupil > 1e-6
    # PLUS +500 rad garbage on sub-1e-6 dust pixels to BOTH target residual_phase.npy AND predicted coherent phase!
    probe_exp_piston = tmp_path / f"veran_probe_piston_{device}"
    _write_mini_supervised_specula_exposure(
        probe_exp_piston,
        pupil,
        seed=9501,
        run_id=f"veran_probe_piston_run_{device}",
        t_steps=3,
        n_fields=8,
        with_probe=False,
    )
    targ_piston_offsets = np.array([-14.25, 6.75, 29.5], dtype=np.float32)[:, None, None]
    shifted_target = (
        np.load(probe_exp / "residual_phase.npy").astype(np.float32)
        + targ_piston_offsets * illum_mask.astype(np.float32)
        + np.float32(500.0) * dust_mask.astype(np.float32)
    )
    np.save(probe_exp_piston / "residual_phase.npy", shifted_target)

    orig_predict_coh = VeranFieldPSFDecoder.predict_coherent_phase

    def _piston_shifted_predict_coh(self: VeranFieldPSFDecoder, spatial_t: torch.Tensor, *, return_modes: bool = False):  # type: ignore[no-untyped-def]
        res = orig_predict_coh(self, spatial_t, return_modes=return_modes)
        phase_out = res[0] if return_modes else res
        assert isinstance(phase_out, torch.Tensor)
        t_len = phase_out.shape[-3]
        pred_offsets = torch.linspace(7.5, -18.25, t_len, device=phase_out.device, dtype=phase_out.dtype).view(
            *([1] * (phase_out.ndim - 3)), t_len, 1, 1
        )
        illum_t = torch.as_tensor(illum_mask, device=phase_out.device)
        dust_t = torch.as_tensor(dust_mask, device=phase_out.device)
        shifted = (
            phase_out
            + pred_offsets * illum_t.to(dtype=phase_out.dtype)
            - 250.0 * dust_t.to(dtype=phase_out.dtype)
        )
        if return_modes:
            return shifted, res[1], res[2]  # type: ignore[index]
        return shifted

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(VeranFieldPSFDecoder, "predict_coherent_phase", _piston_shifted_predict_coh)
        veran_probe_piston = _capture_supervised_probe(
            veran_model,
            probe_exp_piston,
            pupil_np,
            [],
            cfg_veran.modes,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode="real",
            step_idx=4,
            epoch_one_based=1,
            lr=1.2e-3,
            schedule_phase="stable",
            device=dev,
            query_chunk=4,
        )
    assert float(veran_probe_piston["veran_phase_rms_rad"]) == pytest.approx(
        float(veran_probe["veran_phase_rms_rad"]),
        rel=0.0,
        abs=1e-6,
    )

    # Analytical known-error check: delta = +0.375 rad on top half of illuminated pupil, -0.375 rad on bottom half
    # (exact zero spatial mean over 16x16 illuminated square -> exact RMS == 0.375 rad!) + arbitrary piston!
    delta_map = np.zeros((256, 256), dtype=np.float32)
    delta_map[0:8, 0:16] = 0.375
    delta_map[8:16, 0:16] = -0.375
    analytic_pred_np = shifted_target + delta_map[None, :, :] - np.float32(11.0) * illum_mask.astype(np.float32)

    def _analytic_predict_coh(self: VeranFieldPSFDecoder, spatial_t: torch.Tensor, *, return_modes: bool = False):  # type: ignore[no-untyped-def]
        res = orig_predict_coh(self, spatial_t, return_modes=return_modes)
        phase_template = res[0] if return_modes else res
        assert isinstance(phase_template, torch.Tensor)
        analytic_t = torch.as_tensor(analytic_pred_np, device=phase_template.device, dtype=torch.float32)
        expanded = analytic_t.view(*([1] * (phase_template.ndim - 3)), *analytic_t.shape).expand_as(phase_template)
        if return_modes:
            return expanded, res[1], res[2]  # type: ignore[index]
        return expanded

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(VeranFieldPSFDecoder, "predict_coherent_phase", _analytic_predict_coh)
        analytic_probe = _capture_supervised_probe(
            veran_model,
            probe_exp_piston,
            pupil_np,
            [],
            cfg_veran.modes,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode="real",
            step_idx=4,
            epoch_one_based=1,
            lr=1.2e-3,
            schedule_phase="stable",
            device=dev,
            query_chunk=4,
        )
    assert float(analytic_probe["veran_phase_rms_rad"]) == pytest.approx(0.375, rel=0.0, abs=1e-6)

    # 2. Clean omission when psf_head == "pixel_softmax" OR when no (0, 0) on-axis query exists in probe!
    pix_probe = _capture_supervised_probe(
        pix_model,
        probe_exp,
        pupil_np,
        [],
        cfg_pix.modes,
        cadence_s=0.002,
        command_delay_steps=1,
        command_mode="real",
        step_idx=4,
        epoch_one_based=1,
        lr=1.2e-3,
        schedule_phase="stable",
        device=dev,
        query_chunk=4,
    )
    assert "veran_phase_rms_rad" not in pix_probe
    assert "probe/veran_phase_rms_rad" not in extract_supervised_probe_scalars(pix_probe)
    fig_pix = render_supervised_probe_figure(pix_probe)
    try:
        assert "R_coh RMS" not in fig_pix._suptitle.get_text()
    finally:
        plt.close(fig_pix)

    orig_epq = psfr_telemetry.exposure_phase_and_psf_queries

    def _offaxis_only_epq(*a: object, **kw: object):  # type: ignore[no-untyped-def]
        tp, q, ts = orig_epq(*a, **kw)
        q_off = q.clone()
        q_off[..., 0] = torch.where(q_off[..., 0].abs() <= 1e-6, torch.full_like(q_off[..., 0], 2.5), q_off[..., 0])
        q_off[..., 1] = torch.where(q_off[..., 1].abs() <= 1e-6, torch.full_like(q_off[..., 1], -1.5), q_off[..., 1])
        return tp, q_off, ts

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(psfr_telemetry, "exposure_phase_and_psf_queries", _offaxis_only_epq)
        mp_ctx.setattr(VeranFieldPSFDecoder, "forward", _spy_veran_fwd)
        fwd_parity_flags.clear()
        offaxis_probe = _capture_supervised_probe(
            veran_model,
            probe_exp,
            pupil_np,
            [],
            cfg_veran.modes,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode="real",
            step_idx=4,
            epoch_one_based=1,
            lr=1.2e-3,
            schedule_phase="stable",
            device=dev,
            query_chunk=4,
        )
    assert fwd_parity_flags == [True, True, True, True]  # 0 extra passes across all 4 chunks
    assert "veran_phase_rms_rad" not in offaxis_probe
    assert "probe/veran_phase_rms_rad" not in extract_supervised_probe_scalars(offaxis_probe)
    fig_off = render_supervised_probe_figure({**offaxis_probe, "veran_phase_rms_rad": np.float32(np.nan)})
    try:
        assert "R_coh RMS" not in fig_off._suptitle.get_text()
    finally:
        plt.close(fig_off)

    if device != "cpu":
        return

    # 3. End-to-end psfr train on veran_otf vs pixel_softmax with --tb-logdir, WSD probes, mid-epoch --resume, and --branch-from!
    train_root = tmp_path / "veran_tb_e2e"
    for idx in range(4):
        _write_mini_supervised_specula_exposure(
            train_root / f"tr_{idx}",
            pupil,
            seed=9600 + idx,
            run_id=f"vtb_tr_{idx}",
            t_steps=2,
            n_fields=18,
            with_probe=False,
        )
    for v_idx in range(2):
        _write_mini_supervised_specula_exposure(
            train_root / f"va_{v_idx}",
            pupil,
            seed=9700 + v_idx,
            run_id=f"vtb_va_{v_idx}",
            t_steps=2,
            n_fields=18,
            with_probe=False,
        )
    train_csv = train_root / "train.csv"
    val_csv = train_root / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir"] + [f"tr_{i}" for i in range(4)]) + "\n", encoding="utf-8")
    val_csv.write_text("exposure_dir\nva_0\nva_1\n", encoding="utf-8")

    def _reload_ea(logdir: Path) -> EventAccumulator:
        ea = EventAccumulator(str(logdir), size_guidance={"images": 0, "scalars": 0})
        ea.Reload()
        return ea

    def _dir_sha256(directory: Path) -> dict[str, str]:
        return {
            p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*"))
            if p.is_file()
        }

    def _veran_train_cli(
        ckpt: Path,
        tb_dir: Path,
        *,
        psf_head: str = "veran_otf",
        anc_w: float = 0.05,
        fov_w: float = 0.01,
        cons_w: float = 0.0,
    ) -> list[str]:
        return [
            "psfr",
            "train",
            str(train_csv),
            "--val-manifest",
            str(val_csv),
            "--psf-head",
            psf_head,
            "--shape-loss",
            "sg_chi2" if psf_head == "veran_otf" else "hellinger",
            "--veran-phase-anchor-weight",
            str(anc_w),
            "--veran-fov-smooth-weight",
            str(fov_w),
            "--consistency-weight",
            str(cons_w),
            "--dim",
            "16",
            "--decoder-dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--phase-depth",
            "1",
            "--psf-depth",
            "1",
            "--frame-chunk",
            "2",
            "--val-queries",
            "4",
            "--grad-accum",
            "2",
            "--epochs",
            "2",
            "--warmup-fraction",
            "0.25",
            "--cooldown-fraction",
            "0.5",
            "--seed",
            "53",
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpt),
            "--tb-logdir",
            str(tb_dir),
        ]

    # 3a. Full veran_otf WSD run -> verify train/loss_veran_*, probe/veran_phase_rms_rad, <=1 MB .npz, zero histograms!
    veran_ckpt = tmp_path / "sup_veran.pt"
    veran_tb = tmp_path / "tb_sup_veran"
    assert cli_main(_veran_train_cli(veran_ckpt, veran_tb)) == 0

    ea_v = _reload_ea(veran_tb)
    assert ea_v.Tags()["histograms"] == []
    for cat_vals in ea_v.Tags().values():
        if isinstance(cat_vals, list):
            for tag_n in cat_vals:
                assert not str(tag_n).startswith(("params/", "grads/"))
    v_scalars = set(ea_v.Tags()["scalars"])
    for req_tag in (
        "train/loss_veran_phase_anchor",
        "train/loss_veran_fov_smooth",
        "probe/phase_rms_rad",
        "probe/veran_phase_rms_rad",
    ):
        assert req_tag in v_scalars, f"Missing {req_tag}"
        assert all(math.isfinite(e.value) for e in ea_v.Scalars(req_tag))
    assert SUPERVISED_PROBE_FIGURE_TAG in ea_v.Tags()["images"]

    v_hist = [
        json.loads(line)
        for line in companion_history_path(veran_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["global_step"] for r in v_hist] == [0, 1, 2, 3]
    for tag_k, loss_k in (
        ("train/loss_veran_phase_anchor", "veran_phase_anchor"),
        ("train/loss_veran_fov_smooth", "veran_fov_smooth"),
    ):
        evs = ea_v.Scalars(tag_k)
        assert [e.step for e in evs] == [0, 1, 2, 3]
        for ev, rec in zip(evs, v_hist, strict=True):
            assert ev.value == pytest.approx(float(rec["train_losses"][loss_k]), rel=1e-6, abs=1e-7)

    v_probes_dir = companion_probes_dir(veran_ckpt)
    v_probe_files = sorted(v_probes_dir.glob("step_*.npz"))
    assert len(v_probe_files) >= 2
    total_probe_bytes = sum(p.stat().st_size for p in v_probe_files)
    assert total_probe_bytes < MAX_PROBES_DIR_BYTES
    tb_veran_probe_by_step = {e.step: e.value for e in ea_v.Scalars("probe/veran_phase_rms_rad")}
    for p_file in v_probe_files:
        assert p_file.stat().st_size <= MAX_PROBE_SNAPSHOT_BYTES
        with np.load(p_file, allow_pickle=False) as pz:
            assert "veran_phase_rms_rad" in pz.files
            v_rms_npz = float(pz["veran_phase_rms_rad"].item())
            assert math.isfinite(v_rms_npz) and v_rms_npz > 0.0
            p_step = int(pz["global_step"].item())
            assert tb_veran_probe_by_step[p_step] == pytest.approx(v_rms_npz, rel=1e-6, abs=1e-7)

    # 3b. Contrast: pixel_softmax run (even if parity weights passed on CLI) omits train/loss_veran_* & probe/veran_phase_rms_rad!
    pix_ckpt = tmp_path / "sup_pix_contrast.pt"
    pix_tb = tmp_path / "tb_sup_pix_contrast"
    assert cli_main(_veran_train_cli(pix_ckpt, pix_tb, psf_head="pixel_softmax", anc_w=0.05, fov_w=0.01)) == 0
    ea_p = _reload_ea(pix_tb)
    p_scalars = set(ea_p.Tags()["scalars"])
    assert "train/loss_veran_phase_anchor" not in p_scalars
    assert "train/loss_veran_fov_smooth" not in p_scalars
    assert "probe/veran_phase_rms_rad" not in p_scalars
    assert "probe/phase_rms_rad" in p_scalars
    for p_file in sorted(companion_probes_dir(pix_ckpt).glob("step_*.npz")):
        with np.load(p_file, allow_pickle=False) as pz:
            assert "veran_phase_rms_rad" not in pz.files

    # 3c. --branch-from <stem>.stable.pt on veran_otf preserves parent .history.jsonl, .probes/, and --tb-logdir!
    parent_tb_snap = _dir_sha256(veran_tb)
    parent_probes_snap = _dir_sha256(v_probes_dir)
    parent_hist_bytes = companion_history_path(veran_ckpt).read_bytes()
    stable_veran = companion_checkpoint_path(veran_ckpt, "stable")
    assert stable_veran.is_file()

    branch_ckpt = tmp_path / "sup_veran_branch.pt"
    branch_tb = tmp_path / "tb_sup_veran_branch"
    assert (
        cli_main(
            _veran_train_cli(branch_ckpt, branch_tb, cons_w=0.1)
            + ["--branch-from", str(stable_veran)]
        )
        == 0
    )
    assert _dir_sha256(veran_tb) == parent_tb_snap
    assert _dir_sha256(v_probes_dir) == parent_probes_snap
    assert companion_history_path(veran_ckpt).read_bytes() == parent_hist_bytes

    ea_br = _reload_ea(branch_tb)
    assert [e.step for e in ea_br.Scalars("train/loss_veran_phase_anchor")] == [2, 3]
    assert [e.step for e in ea_br.Scalars("train/loss_veran_fov_smooth")] == [2, 3]
    assert all(e.step >= 2 for tag in ea_br.Tags()["scalars"] for e in ea_br.Scalars(tag))
    assert "probe/veran_phase_rms_rad" in ea_br.Tags()["scalars"]
    br_hist = [
        json.loads(line)
        for line in companion_history_path(branch_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["global_step"] for r in br_hist] == [0, 1, 2, 3]
    br_probes = sorted(companion_probes_dir(branch_ckpt).glob("step_*.npz"))
    assert sum(p.stat().st_size for p in br_probes) < MAX_PROBES_DIR_BYTES
    assert all(p.stat().st_size <= MAX_PROBE_SNAPSHOT_BYTES for p in br_probes)

    # 3d. SIGUSR1 mid-epoch preemption + --resume (omitting --psf-head to verify seamless checkpoint inheritance!)
    res_ckpt = tmp_path / "sup_veran_resume.pt"
    res_tb = tmp_path / "tb_sup_veran_resume"
    orig_clip = psfr_runners.clip_psfr_grad_norms
    clip_calls = [0]

    def _preempt_after_step0(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        clip_calls[0] += 1
        if clip_calls[0] == 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_clip(*c_args, **c_kwargs)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(psfr_runners, "clip_psfr_grad_norms", _preempt_after_step0)
        assert cli_main(_veran_train_cli(res_ckpt, res_tb)) == 0

    mid_state = torch.load(res_ckpt, map_location="cpu", weights_only=True)
    assert mid_state["global_step"] == 1
    assert set(mid_state.keys()) == set(torch.load(veran_ckpt, map_location="cpu", weights_only=True).keys())

    # Inject stale post-step-1 scalar events to prove --resume sets purge_step=1
    stale_w = SummaryWriter(log_dir=str(res_tb))
    stale_w.add_scalar("train/loss_veran_phase_anchor", 999.0, global_step=1)
    stale_w.add_scalar("train/loss_veran_phase_anchor", 999.0, global_step=2)
    stale_w.flush()
    stale_w.close()

    resume_cli = _veran_train_cli(res_ckpt, res_tb) + ["--resume"]
    psf_head_idx = resume_cli.index("--psf-head")
    del resume_cli[psf_head_idx : psf_head_idx + 2]  # Verify implicit psf_head="veran_otf" inheritance on --resume
    assert cli_main(resume_cli) == 0

    res_hist = [
        json.loads(line)
        for line in companion_history_path(res_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["global_step"] for r in res_hist] == [0, 1, 2, 3]
    ea_res = _reload_ea(res_tb)
    anc_events = ea_res.Scalars("train/loss_veran_phase_anchor")
    assert [e.step for e in anc_events] == [0, 1, 2, 3]
    for ev, rec in zip(anc_events, res_hist, strict=True):
        assert ev.value < 100.0
        assert ev.value == pytest.approx(float(rec["train_losses"]["veran_phase_anchor"]), rel=1e-6, abs=1e-7)
    assert "probe/veran_phase_rms_rad" in ea_res.Tags()["scalars"]


@pytest.mark.parametrize("device", _available_devices())
def test_unified_otf_zero_extra_pass_phase_routing_piston_and_mismatched_pupil(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 2.3: unified_otf omits phase_decoder, rejects mismatched phase_pupil_amplitude, enforces zero piston & outside support, and reuses (0,0) 1250 nm phase with zero extra pass."""
    from ultimate_project.models import (
        ExposureConfig,
        PSFReconstructionTransformer,
        UnifiedVeranFieldPSFDecoder,
    )
    import ultimate_project.models.psfr as psfr_mod
    from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS, generate_subaru_pupil

    dev = torch.device(device)
    subaru256 = generate_subaru_pupil(npix=256, device=dev, dtype=torch.float32)
    # Add sub-1e-6 roundoff dust pixels outside pupil > 1e-6 to verify exact 0.0 outside-pupil support
    subaru256_dust = subaru256.clone()
    subaru256_dust[0, 0] = 5.0e-7
    subaru256_dust[0, 255] = 2.0e-12
    mask = subaru256_dust > PUPIL_SUPPORT_EPS

    cfg_un = ExposureConfig(
        dim=32,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        psf_depth=3,
        frame_chunk=2,
        otf_frame_chunk=2,
        psf_head="unified_otf",
    )

    # 1. Fail-fast ValueError on mismatched phase_pupil_amplitude shape ([320, 320] vs [256, 256]) or mismatched support
    subaru320 = generate_subaru_pupil(npix=320, device=dev, dtype=torch.float32)
    with pytest.raises(ValueError, match="phase_pupil_amplitude"):
        PSFReconstructionTransformer(subaru256_dust, cfg_un, phase_pupil_amplitude=subaru320)

    altered_support = subaru256_dust.clone()
    altered_support[128, 128] = 1.0  # inside secondary obscuration -> mismatched support!
    with pytest.raises(ValueError, match="phase_pupil_amplitude"):
        PSFReconstructionTransformer(subaru256_dust, cfg_un, phase_pupil_amplitude=altered_support)

    # 2. Construct unified_otf model: phase_decoder is None
    torch.manual_seed(2033)
    model = PSFReconstructionTransformer(subaru256_dust, cfg_un).to(dev).eval()
    assert model.phase_decoder is None
    assert isinstance(model.psf_decoder, UnifiedVeranFieldPSFDecoder)
    assert not any(k.startswith("phase_decoder.") for k in model.state_dict())

    gen = torch.Generator(device="cpu").manual_seed(2034)
    frames = (100.0 * torch.rand((2, 3, 224, 224), generator=gen, dtype=torch.float32)).to(dev)
    dm_commands = torch.randn((2, 3, 702), generator=gen, dtype=torch.float32).to(dev)

    # Query sets: (a) (0, 0) at 1250 nm, (b) (0, 0) ONLY at 2200 nm, (c) paired 1250+2200 nm,
    #             (d) strictly off-axis |x| > 1.0 arcsec, (e) mixed batch (row 0 on-axis 2200 nm, row 1 off-axis)
    q_on_1250 = torch.tensor(
        [
            [[0.0, 0.0, 1250.0], [3.5, -2.0, 2200.0]],
            [[0.0, 0.0, 1250.0], [3.5, -2.0, 2200.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )
    q_on_2200 = torch.tensor(
        [
            [[0.0, 0.0, 2200.0], [3.5, -2.0, 1250.0]],
            [[0.0, 0.0, 2200.0], [3.5, -2.0, 1250.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )
    q_paired_jk = torch.tensor(
        [
            [[0.0, 0.0, 1250.0], [0.0, 0.0, 2200.0], [4.0, -3.0, 1250.0], [4.0, -3.0, 2200.0]],
            [[0.0, 0.0, 1250.0], [0.0, 0.0, 2200.0], [4.0, -3.0, 1250.0], [4.0, -3.0, 2200.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )
    q_off_only = torch.tensor(
        [
            [[2.5, -1.5, 1250.0], [-4.0, 3.0, 2200.0]],
            [[2.5, -1.5, 1250.0], [-4.0, 3.0, 2200.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )
    q_mixed = torch.tensor(
        [
            [[0.0, 0.0, 2200.0], [3.5, -2.0, 1250.0]],
            [[2.5, -1.5, 2200.0], [3.5, -2.0, 1250.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )

    with torch.no_grad():
        # Verify model.decode_phase(memory) skips R_uncert and Matrix DTFT completely
        uncert_calls = [0]
        dtft_calls = [0]
        orig_uncert = UnifiedVeranFieldPSFDecoder.predict_uncertainty_structure_function
        orig_dtft = psfr_mod.separable_matrix_dtft

        def _spy_uncert(self_d, *a, **kw):  # type: ignore[no-untyped-def]
            uncert_calls[0] += 1
            return orig_uncert(self_d, *a, **kw)

        def _spy_dtft(*a, **kw):  # type: ignore[no-untyped-def]
            dtft_calls[0] += 1
            return orig_dtft(*a, **kw)

        mem = model.encode(frames, dm_commands)
        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "predict_uncertainty_structure_function", _spy_uncert)
        monkeypatch.setattr(psfr_mod, "separable_matrix_dtft", _spy_dtft)
        phase_ref = model.decode_phase(mem)
        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "predict_uncertainty_structure_function", orig_uncert)
        monkeypatch.setattr(psfr_mod, "separable_matrix_dtft", orig_dtft)
        assert uncert_calls[0] == 0 and dtft_calls[0] == 0

        assert phase_ref.shape == (2, 3, 256, 256)
        assert phase_ref.dtype == torch.float32
        # Zero spatial mean over pupil > 1e-6 (atol=1e-6) and exact 0.0 outside pupil > 1e-6 (rtol=0, atol=0)
        piston_mean = phase_ref[:, :, mask].mean(dim=-1)
        assert torch.allclose(piston_mean, torch.zeros_like(piston_mean), atol=1e-6)
        assert torch.equal(phase_ref[:, :, ~mask], torch.zeros_like(phase_ref[:, :, ~mask]))

        # Spy on decode_field_latents & decode_on_axis_phase to verify (0.0, 0.0) runs STRICTLY ONCE per exposure sample!
        total_on_axis_evals = [0]
        fallback_calls = [0]
        orig_dec_latents = UnifiedVeranFieldPSFDecoder.decode_field_latents
        orig_dec_oa = UnifiedVeranFieldPSFDecoder.decode_on_axis_phase

        def _spy_dec_latents(self_d, mem_arg, xy_arg, **kw):  # type: ignore[no-untyped-def]
            is_on = (xy_arg.detach().abs() <= 1e-6).all(dim=-1)
            total_on_axis_evals[0] += int(is_on.sum().item())
            return orig_dec_latents(self_d, mem_arg, xy_arg, **kw)

        def _spy_dec_oa(self_d, *a, **kw):  # type: ignore[no-untyped-def]
            fallback_calls[0] += 1
            return orig_dec_oa(self_d, *a, **kw)

        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "decode_field_latents", _spy_dec_latents)
        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "decode_on_axis_phase", _spy_dec_oa)

        for label, q_in, expect_fallback in (
            ("on_1250", q_on_1250, 0),
            ("on_2200", q_on_2200, 0),
            ("paired_jk", q_paired_jk, 0),
            ("off_only", q_off_only, 1),
            ("mixed", q_mixed, 1),
        ):
            total_on_axis_evals[0] = 0
            fallback_calls[0] = 0
            out = model(frames, dm_commands, q_in)
            assert out["psf"].shape == (2, q_in.shape[1], 128, 128)
            assert out["phase_j_rad"].shape == (2, 3, 256, 256)
            assert fallback_calls[0] == expect_fallback, f"{label}: fallback_calls={fallback_calls[0]}"
            assert total_on_axis_evals[0] == 2, (
                f"{label}: (0, 0) evaluated {total_on_axis_evals[0]} times across B=2 instead of strictly 2 (1 per sample)!"
            )
            assert torch.allclose(out["phase_j_rad"], phase_ref, rtol=1e-5, atol=1e-6), label
            assert torch.equal(out["phase_j_rad"][:, :, ~mask], torch.zeros_like(out["phase_j_rad"][:, :, ~mask]))
            p_m = out["phase_j_rad"][:, :, mask].mean(dim=-1)
            assert torch.allclose(p_m, torch.zeros_like(p_m), atol=1e-6)

        # Also verify return_veran_parity_aux=True executes zero extra cross-attention passes
        total_on_axis_evals[0] = 0
        fallback_calls[0] = 0
        out_aux = model(frames, dm_commands, q_paired_jk, return_veran_parity_aux=True)
        assert fallback_calls[0] == 0 and total_on_axis_evals[0] == 2
        assert torch.allclose(out_aux["phase_j_rad"], phase_ref, rtol=1e-5, atol=1e-6)
        assert out_aux["veran_parity_aux"] is not None
        assert torch.equal(out_aux["veran_parity_aux"]["on_axis_phase"], out_aux["phase_j_rad"])

        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "decode_field_latents", orig_dec_latents)
        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "decode_on_axis_phase", orig_dec_oa)


@pytest.mark.parametrize("device", _available_devices())
def test_unified_otf_permutation_symmetry_command_conditioning_and_bf16_gradients(
    device: str,
) -> None:
    """Task 2.3: unified_otf frame-order permutation symmetry, DM command conditioning + psf_use_commands=False, consistency, and warning-free bf16 gradients."""
    import warnings

    from ultimate_project.models import (
        ExposureConfig,
        ExposureMemory,
        PSFReconstructionTransformer,
        TelemetryAdapter,
        UnifiedVeranFieldPSFDecoder,
    )
    from ultimate_project.optics import canonical_j_filter

    dev = torch.device(device)
    coords = torch.linspace(-1.0, 1.0, 32, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pupil32 = ((xx.square() + yy.square()) <= 1.0).to(torch.float32)

    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        psf_depth=3,
        frame_chunk=2,
        otf_frame_chunk=2,
        stamp=16,
        fft_size=64,
        psf_head="unified_otf",
    )
    torch.manual_seed(2035)
    model = PSFReconstructionTransformer(
        pupil32,
        cfg,
        telemetry_adapters={"wind": TelemetryAdapter(2, cfg.dim)},
    ).to(dev)
    assert model.phase_decoder is None
    assert isinstance(model.psf_decoder, UnifiedVeranFieldPSFDecoder)

    gen = torch.Generator(device="cpu").manual_seed(2036)
    frames = (50.0 * torch.rand((2, 4, 28, 28), generator=gen, dtype=torch.float32)).to(dev)
    cmds = torch.randn((2, 4, 6), generator=gen, dtype=torch.float32).to(dev)
    tel = {
        "wind": (
            torch.randn((2, 2, 2), generator=gen, dtype=torch.float32).to(dev),
            torch.tensor([[0.5, 2.5], [1.0, 3.0]], device=dev, dtype=torch.float32),
        )
    }
    queries = torch.tensor(
        [
            [[0.0, 0.0, 1250.0], [3.5, -2.5, 2200.0], [-5.0, 4.0, 1250.0]],
            [[0.0, 0.0, 2200.0], [3.5, -2.5, 1250.0], [-5.0, 4.0, 2200.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )

    # 1. Exact frame-order permutation symmetry across [B, Q, 3], query_filter_psf, and accumulate_long_exposure_psf_cube
    model.eval()
    perm = torch.tensor([2, 0, 3, 1], device=dev, dtype=torch.long)
    with torch.no_grad():
        mem = model.encode(frames, cmds, telemetry=tel)
        mem_perm = ExposureMemory(
            subapertures=mem.subapertures[:, perm],
            commands=mem.commands[:, perm],
            patch_ids=mem.patch_ids[:, perm],
            context=mem.context,
        )
        psf_orig = model.psf_decoder(mem, queries)
        psf_perm = model.psf_decoder(mem_perm, queries)
        assert torch.allclose(psf_orig, psf_perm, rtol=1e-5, atol=1e-6)

        ph_orig = model.decode_phase(mem)
        ph_perm = model.decode_phase(mem_perm)
        assert torch.allclose(ph_orig[:, perm], ph_perm, rtol=1e-5, atol=1e-6)

        sf_j = canonical_j_filter(5, pixel_scale_mas=20.57, zenith_angle_deg=35.0, parallactic_angle_deg=15.0)
        filt_orig = model.query_filter_psf(mem, queries[..., :2], sf_j)
        filt_perm = model.query_filter_psf(mem_perm, queries[..., :2], sf_j)
        assert torch.allclose(filt_orig, filt_perm, rtol=1e-5, atol=1e-6)

        cube_orig = model.accumulate_long_exposure_psf_cube([mem], queries[..., :2], sf_j)
        cube_perm = model.accumulate_long_exposure_psf_cube([mem_perm], queries[..., :2], sf_j)
        assert torch.allclose(cube_orig, cube_perm, rtol=1e-5, atol=1e-6)

        # Active DM command conditioning: perturbing memory.commands strictly changes PSF
        mem_cmd_perturbed = ExposureMemory(
            subapertures=mem.subapertures,
            commands=mem.commands + 3.0,
            patch_ids=mem.patch_ids,
            context=mem.context,
        )
        psf_cmd_perturbed = model.psf_decoder(mem_cmd_perturbed, queries)
        assert float((psf_cmd_perturbed - psf_orig).abs().max().item()) > 0.0

    # 2. Warning-free bfloat16 autocast forward + backward across all 3 blocks, command_key_ids, optical heads, and consistency
    model.train()
    model.zero_grad(set_to_none=True)
    amp_enabled = dev.type in ("cpu", "cuda")
    amp_dev = dev.type if amp_enabled else "cpu"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(frames, cmds, queries, telemetry=tel)
            cons_det = model.on_axis_consistency(out, queries, detach_propagated=True, shape_loss="sg_chi2")
            cons_att = model.on_axis_consistency(out, queries, detach_propagated=False, shape_loss="hellinger")
            total_loss = out["phase_j_rad"].square().mean() + out["psf"].square().mean() + 0.1 * (cons_det + cons_att)
        total_loss.backward()

    user_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert user_warns == [], f"Unexpected UserWarnings under bf16 autocast: {user_warns}"
    assert model.psf_decoder.command_key_ids is not None
    assert model.psf_decoder.command_key_ids.grad is not None
    assert float(model.psf_decoder.command_key_ids.grad.abs().max().item()) > 0.0

    for p_name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {p_name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {p_name}"
        assert float(param.grad.abs().max().item()) > 0.0, f"Zero gradient on {p_name}"

    # 3. psf_use_commands=False omits command_key_ids from state_dict() and leaves zero unused parameters (including T=1)
    cfg_no_cmd = dataclasses.replace(cfg, psf_use_commands=False) if "dataclasses" in locals() else ExposureConfig(
        frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=24, decoder_dim=16, heads=2,
        encoder_pairs=1, psf_depth=3, frame_chunk=2, otf_frame_chunk=2, stamp=16, fft_size=64,
        psf_head="unified_otf", psf_use_commands=False,
    )
    m_no_cmd = PSFReconstructionTransformer(pupil32, cfg_no_cmd).to(dev).train()
    assert m_no_cmd.psf_decoder.command_key_ids is None
    assert not any("command_key_ids" in k for k in m_no_cmd.state_dict())
    out_t1 = m_no_cmd(frames[:, :1], cmds[:, :1], queries)
    (out_t1["phase_j_rad"].square().mean() + out_t1["psf"].square().mean()).backward()
    for p_name, param in m_no_cmd.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad T=1 grad on {p_name}"


@pytest.mark.parametrize("device", _available_devices())
def test_unified_otf_optimizer_partitioning_asymmetric_no_commands_and_freeze(device: str) -> None:
    """Verify disjoint/complete Muon + 2/4-group AdamW partitioning, psf_use_commands=False, and encoder freeze on unified_otf."""
    from ultimate_project.models import (
        ExposureConfig,
        PSFReconstructionTransformer,
        TelemetryAdapter,
        UnifiedVeranFieldPSFDecoder,
    )
    from ultimate_project.optics.pupil import generate_subaru_pupil
    from ultimate_project.training.optimizers import (
        build_exposure_optimizers,
        clip_psfr_grad_norms,
        freeze_encoder_for_step,
        partition_exposure_encoder_decoder_parameters,
        partition_exposure_parameters,
        set_all_lrs,
        zero_optimizers,
    )

    dev = torch.device(device)
    pupil32 = generate_subaru_pupil(32, dtype=torch.float32)

    for use_cmds in (True, False):
        cfg = ExposureConfig(
            frame_size=28,
            patch_grid=4,
            modes=6,
            command_tokens=3,
            dim=24,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=2,
            frame_chunk=2,
            otf_frame_chunk=2,
            stamp=16,
            fft_size=64,
            psf_head="unified_otf",
            psf_use_commands=use_cmds,
        )
        model = PSFReconstructionTransformer(
            pupil32,
            cfg,
            telemetry_adapters={"wind": TelemetryAdapter(2, cfg.dim)},
        ).to(dev)
        assert model.phase_decoder is None
        assert isinstance(model.psf_decoder, UnifiedVeranFieldPSFDecoder)

        all_trainable = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
        muon_p, decay_p, nodecay_p = partition_exposure_parameters(model)
        muon_ids = {id(p) for p in muon_p}
        decay_ids = {id(p) for p in decay_p}
        nodecay_ids = {id(p) for p in nodecay_p}

        assert len(muon_ids) == len(muon_p)
        assert len(decay_ids) == len(decay_p)
        assert len(nodecay_ids) == len(nodecay_p)
        assert muon_ids.isdisjoint(decay_ids)
        assert muon_ids.isdisjoint(nodecay_ids)
        assert decay_ids.isdisjoint(nodecay_ids)
        assert (muon_ids | decay_ids | nodecay_ids) == set(all_trainable)

        # Every psf_decoder.blocks[i] 2D matrix (including asymmetric [16, 24] k_proj/v_proj) routes to Muon
        dec = model.psf_decoder
        for blk in dec.blocks:
            for mat in (
                blk.cross.q_proj.weight,
                blk.cross.k_proj.weight,
                blk.cross.v_proj.weight,
                blk.cross.proj.weight,
                blk.mlp.fc1.weight,
                blk.mlp.fc2.weight,
            ):
                assert mat.ndim == 2
                assert id(mat) in muon_ids
            assert tuple(blk.cross.k_proj.weight.shape) == (16, 24)
            assert tuple(blk.cross.v_proj.weight.shape) == (16, 24)

        # Non-block 2D optical/embedding Linear weights route strictly to AdamW decay
        for lin_w in (
            dec.field_embed[0].weight,
            dec.field_embed[2].weight,
            dec.pupil_query_pos.proj.weight,
            dec.pupil_moment_proj.weight,
            dec.spot_pos_embed.proj.weight,
            dec.modal_bottleneck.weight,
            dec.zernike_head.weight,
            dec.patch_head.weight,
            dec.uncert_head.weight,
        ):
            assert lin_w.ndim == 2
            assert id(lin_w) in decay_ids

        # Norms, biases, LayerScale, pos_gain, and query/slot/type tokens route strictly to AdamW no-decay
        expected_nodecay = [
            dec.norm.weight,
            dec.uncert_mean_norm.weight,
            dec.uncert_std_norm.weight,
            dec.pupil_query_pos.pos_gain,
            dec.spot_pos_embed.pos_gain,
            dec.spatial_query_token,
            dec.summary_query_token,
            dec.spot_type,
            dec.zernike_head.bias,
            dec.patch_head.bias,
            dec.uncert_head.bias,
        ]
        if use_cmds:
            assert dec.command_key_ids is not None
            expected_nodecay.append(dec.command_key_ids)
        else:
            assert dec.command_key_ids is None
        assert dec.context_type is not None
        expected_nodecay.append(dec.context_type)
        for nd_p in expected_nodecay:
            assert id(nd_p) in nodecay_ids

        # Encoder/decoder 6-way split for encoder_lr_scale != 1.0
        split = partition_exposure_encoder_decoder_parameters(model)
        split_sets = [set(map(id, split[k])) for k in ("enc_muon", "dec_muon", "enc_decay", "dec_decay", "enc_no_decay", "dec_no_decay")]
        for i, s_i in enumerate(split_sets):
            for s_j in split_sets[i + 1 :]:
                assert s_i.isdisjoint(s_j)
        assert set().union(*split_sets) == set(all_trainable)
        assert (split_sets[0] | split_sets[1]) == muon_ids
        assert (split_sets[2] | split_sets[3]) == decay_ids
        assert (split_sets[4] | split_sets[5]) == nodecay_ids

    if not hasattr(torch.optim, "Muon"):
        return

    # Verify 2-group (encoder_lr_scale=1.0) and 4-group (encoder_lr_scale=0.25) optimizer construction + freeze_encoder_for_step
    cfg_opt = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        psf_depth=2,
        frame_chunk=2,
        otf_frame_chunk=2,
        stamp=16,
        fft_size=64,
        psf_head="unified_otf",
    )
    m_1 = PSFReconstructionTransformer(pupil32, cfg_opt).to(dev).train()
    muon_1, adamw_1 = build_exposure_optimizers(m_1, lr=4e-4, weight_decay=0.05, encoder_lr_scale=1.0)
    assert len(muon_1.param_groups) == 1
    assert len(adamw_1.param_groups) == 2
    assert [g["weight_decay"] for g in adamw_1.param_groups] == [0.05, 0.0]

    m_s = PSFReconstructionTransformer(pupil32, cfg_opt).to(dev).train()
    muon_s, adamw_s = build_exposure_optimizers(m_s, lr=4e-4, weight_decay=0.05, encoder_lr_scale=0.25)
    assert len(muon_s.param_groups) == 2
    assert len(adamw_s.param_groups) == 4
    assert [g["lr"] for g in muon_s.param_groups] == [pytest.approx(1e-4), pytest.approx(4e-4)]
    assert [g["lr"] for g in adamw_s.param_groups] == [
        pytest.approx(1e-4),
        pytest.approx(1e-4),
        pytest.approx(4e-4),
        pytest.approx(4e-4),
    ]
    set_all_lrs(2e-4, muon_s, adamw_s)
    assert [g["lr"] for g in muon_s.param_groups] == [pytest.approx(5e-5), pytest.approx(2e-4)]

    # Step 1 with encoder frozen -> encoder parameters remain bitwise identical while psf_decoder updates!
    gen = torch.Generator(device="cpu").manual_seed(3101)
    frames = (40.0 * torch.rand((1, 2, 28, 28), generator=gen, dtype=torch.float32)).to(dev)
    cmds = torch.randn((1, 2, 6), generator=gen, dtype=torch.float32).to(dev)
    queries = torch.tensor([[[0.0, 0.0, 1250.0], [4.0, -3.0, 2200.0]]], device=dev, dtype=torch.float32)

    enc_before = {k: v.detach().clone() for k, v in m_s.encoder.state_dict().items()}
    dec_before = {k: v.detach().clone() for k, v in m_s.psf_decoder.state_dict().items()}
    zero_optimizers(muon_s, adamw_s)
    out = m_s(frames, cmds, queries)
    (out["phase_j_rad"].square().mean() + out["psf"].square().mean()).backward()
    freeze_encoder_for_step(m_s)
    mn_norm, aw_norm = clip_psfr_grad_norms(muon_s, adamw_s, max_norm=1.0)
    assert mn_norm > 0.0 and aw_norm > 0.0
    muon_s.step()
    adamw_s.step()

    for k, v_after in m_s.encoder.state_dict().items():
        assert torch.equal(v_after, enc_before[k]), f"Frozen encoder param {k} changed!"
    dec_diffs = [
        float((v_after - dec_before[k]).abs().max().item())
        for k, v_after in m_s.psf_decoder.state_dict().items()
        if v_after.is_floating_point() and not k.startswith("_")
    ]
    assert max(dec_diffs) > 0.0


def test_unified_otf_pretrain_transfer_wsd_probes_resume_branch_and_flux_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Stage-1 interleaved/omega transfer, zero-extra-pass WSD probes, layerscale_rms, resume/branch, and calibrate-flux rejection on unified_otf."""
    import hashlib
    import json
    import os
    import signal
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.models.psfr import UnifiedVeranFieldPSFDecoder
    import ultimate_project.training.psfr_runners as psfr_runners
    import ultimate_project.training.psfr_telemetry as psfr_telemetry
    from ultimate_project.training.psfr_runners import (
        companion_checkpoint_path,
        run_psfr_calibrate_flux,
        run_psfr_pretrain,
        run_psfr_train,
    )
    from ultimate_project.training.psfr_telemetry import (
        MAX_PROBES_DIR_BYTES,
        MAX_PROBE_SNAPSHOT_BYTES,
        SUPERVISED_PROBE_FIGURE_TAG,
        _capture_supervised_probe,
        companion_history_path,
        companion_probes_dir,
        compute_layerscale_rms,
        extract_supervised_probe_scalars,
        render_supervised_probe_figure,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for unified_otf training and transfer tests")

    # Pupil with sub-1e-6 dust pixels to verify strict `pupil > 1e-6` support masking
    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    pupil[20:24, 20:24] = 5e-7
    pupil_np = pupil.numpy()
    illum_mask = pupil_np > 1e-6
    dust_mask = (pupil_np > 0.0) & (~illum_mask)

    data_root = tmp_path / "u_data"
    for idx in range(4):
        _write_mini_supervised_specula_exposure(
            data_root / f"tr_{idx}",
            pupil,
            seed=9810 + idx,
            run_id=f"u_tr_{idx}",
            t_steps=2,
            n_fields=8,
            with_probe=False,
        )
    for v_idx in range(2):
        _write_mini_supervised_specula_exposure(
            data_root / f"va_{v_idx}",
            pupil,
            seed=9910 + v_idx,
            run_id=f"u_va_{v_idx}",
            t_steps=2,
            n_fields=8,
            with_probe=False,
        )
    pre_csv = data_root / "pretrain.csv"
    pre_csv.write_text(
        "\n".join(["exposure_dir,max_wind_mps"] + [f"tr_{i},12.0" for i in range(4)]) + "\n",
        encoding="utf-8",
    )
    train_csv = data_root / "train.csv"
    val_csv = data_root / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir"] + [f"tr_{i}" for i in range(4)]) + "\n", encoding="utf-8")
    val_csv.write_text("exposure_dir\nva_0\nva_1\n", encoding="utf-8")

    # 1. Zero-extra-pass _capture_supervised_probe spy check + piston invariance + compute_layerscale_rms check
    cfg_u = ExposureConfig(
        dim=16,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        psf_depth=2,
        frame_chunk=2,
        otf_frame_chunk=2,
        num_registers=16,
        coherent_fourier_max_cycles=16,
        uncert_polar_rings=5,
        psf_head="unified_otf",
    )
    u_model = PSFReconstructionTransformer(pupil, cfg_u)
    ls_rms = compute_layerscale_rms(u_model)
    assert set(ls_rms) == {"all", "encoder", "psf_decoder"}
    assert "phase_decoder" not in ls_rms

    on_axis_flags: list[bool] = []
    decode_latents_calls = 0
    decode_oa_calls = 0
    orig_u_fwd = UnifiedVeranFieldPSFDecoder.forward
    orig_u_lat = UnifiedVeranFieldPSFDecoder.decode_field_latents
    orig_u_oa = UnifiedVeranFieldPSFDecoder.decode_on_axis_phase

    def _spy_u_fwd(
        self: UnifiedVeranFieldPSFDecoder,
        memory,
        queries,
        *,
        return_parity_aux: bool = False,
        return_on_axis_phase: bool = False,
    ):  # type: ignore[no-untyped-def]
        on_axis_flags.append(bool(return_on_axis_phase))
        return orig_u_fwd(
            self,
            memory,
            queries,
            return_parity_aux=return_parity_aux,
            return_on_axis_phase=return_on_axis_phase,
        )

    def _spy_u_lat(self: UnifiedVeranFieldPSFDecoder, *a: object, **kw: object):  # type: ignore[no-untyped-def]
        nonlocal decode_latents_calls
        decode_latents_calls += 1
        return orig_u_lat(self, *a, **kw)  # type: ignore[arg-type]

    def _spy_u_oa(self: UnifiedVeranFieldPSFDecoder, *a: object, **kw: object):  # type: ignore[no-untyped-def]
        nonlocal decode_oa_calls
        decode_oa_calls += 1
        return orig_u_oa(self, *a, **kw)  # type: ignore[arg-type]

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(UnifiedVeranFieldPSFDecoder, "forward", _spy_u_fwd)
        mp_ctx.setattr(UnifiedVeranFieldPSFDecoder, "decode_field_latents", _spy_u_lat)
        mp_ctx.setattr(UnifiedVeranFieldPSFDecoder, "decode_on_axis_phase", _spy_u_oa)
        u_probe = _capture_supervised_probe(
            u_model,
            data_root / "va_0",
            pupil_np,
            [],
            cfg_u.modes,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode="real",
            step_idx=2,
            epoch_one_based=1,
            lr=1e-3,
            schedule_phase="stable",
            device=torch.device("cpu"),
            query_chunk=4,
        )
    # 8 fields * 2 bands = 16 queries -> 4 chunks of 4; chunk 0 has (0, 0), so decode_on_axis_phase runs 0 times!
    assert on_axis_flags == [True, False, False, False]
    assert decode_latents_calls == 4
    assert decode_oa_calls == 0
    assert "veran_phase_rms_rad" in u_probe
    assert float(u_probe["veran_phase_rms_rad"]) == pytest.approx(
        float(u_probe["phase_rms_rad"]), rel=0.0, abs=1e-6
    )

    # Off-axis-only probe queries fallback: 0 chunks have (0, 0), so decode_on_axis_phase runs strictly once!
    orig_epq_u = psfr_telemetry.exposure_phase_and_psf_queries

    def _offaxis_only_epq_u(*a: object, **kw: object):  # type: ignore[no-untyped-def]
        tp, q, ts = orig_epq_u(*a, **kw)
        q_off = q.clone()
        q_off[..., 0] = torch.where(q_off[..., 0].abs() <= 1e-6, torch.full_like(q_off[..., 0], 3.0), q_off[..., 0])
        q_off[..., 1] = torch.where(q_off[..., 1].abs() <= 1e-6, torch.full_like(q_off[..., 1], -2.0), q_off[..., 1])
        return tp, q_off, ts

    on_axis_flags.clear()
    decode_latents_calls = 0
    decode_oa_calls = 0
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(psfr_telemetry, "exposure_phase_and_psf_queries", _offaxis_only_epq_u)
        mp_ctx.setattr(UnifiedVeranFieldPSFDecoder, "forward", _spy_u_fwd)
        mp_ctx.setattr(UnifiedVeranFieldPSFDecoder, "decode_field_latents", _spy_u_lat)
        mp_ctx.setattr(UnifiedVeranFieldPSFDecoder, "decode_on_axis_phase", _spy_u_oa)
        u_probe_off = _capture_supervised_probe(
            u_model,
            data_root / "va_0",
            pupil_np,
            [],
            cfg_u.modes,
            cadence_s=0.002,
            command_delay_steps=1,
            command_mode="real",
            step_idx=2,
            epoch_one_based=1,
            lr=1e-3,
            schedule_phase="stable",
            device=torch.device("cpu"),
            query_chunk=4,
        )
    assert on_axis_flags == [False, False, False, False]
    assert decode_oa_calls == 1
    assert decode_latents_calls == 5
    assert float(u_probe_off["veran_phase_rms_rad"]) == pytest.approx(
        float(u_probe_off["phase_rms_rad"]), rel=0.0, abs=1e-6
    )
    sc_u = extract_supervised_probe_scalars(u_probe)
    assert sc_u["probe/veran_phase_rms_rad"] == pytest.approx(sc_u["probe/phase_rms_rad"], rel=0.0, abs=1e-6)
    fig_u = render_supervised_probe_figure(u_probe)
    try:
        assert "R_coh RMS=" in fig_u._suptitle.get_text()
    finally:
        plt.close(fig_u)

    # Piston & sub-1e-6 dust invariance on unified_otf probe
    piston_exp = tmp_path / "u_probe_piston"
    _write_mini_supervised_specula_exposure(
        piston_exp,
        pupil,
        seed=9910,
        run_id="u_va_piston",
        t_steps=2,
        n_fields=8,
        with_probe=False,
    )
    shifted_targ = (
        np.load(data_root / "va_0" / "residual_phase.npy").astype(np.float32)
        + np.array([-9.5, 17.25], dtype=np.float32)[:, None, None] * illum_mask.astype(np.float32)
        + np.float32(400.0) * dust_mask.astype(np.float32)
    )
    np.save(piston_exp / "residual_phase.npy", shifted_targ)
    u_probe_piston = _capture_supervised_probe(
        u_model,
        piston_exp,
        pupil_np,
        [],
        cfg_u.modes,
        cadence_s=0.002,
        command_delay_steps=1,
        command_mode="real",
        step_idx=2,
        epoch_one_based=1,
        lr=1e-3,
        schedule_phase="stable",
        device=torch.device("cpu"),
        query_chunk=4,
    )
    assert float(u_probe_piston["veran_phase_rms_rad"]) == pytest.approx(
        float(u_probe["veran_phase_rms_rad"]), rel=0.0, abs=1e-6
    )
    assert float(u_probe_piston["veran_phase_rms_rad"]) == pytest.approx(
        float(u_probe_piston["phase_rms_rad"]), rel=0.0, abs=1e-6
    )

    # 2. strict=True Stage-1 psfr pretrain (BOTH interleaved and omega, num_registers=16) -> psfr train --psf-head unified_otf
    pre_ckpts: dict[str, Path] = {}
    for attn_mode in ("interleaved", "omega"):
        p_ckpt = tmp_path / f"pre_{attn_mode}.pt"
        run_psfr_pretrain(
            parse_args(
                [
                    "psfr",
                    "pretrain",
                    str(pre_csv),
                    "--checkpoint",
                    str(p_ckpt),
                    "--subaperture-pitch-m",
                    "0.24757",
                    "--encoder-attention",
                    attn_mode,
                    "--num-registers",
                    "16",
                    "--dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "3" if attn_mode == "omega" else "1",
                    "--max-targets",
                    "4",
                    "--grad-accum",
                    "2",
                    "--max-steps",
                    "1",
                    "--no-probes",
                    "--device",
                    "cpu",
                ]
            )
        )
        assert p_ckpt.is_file()
        pre_ckpts[attn_mode] = p_ckpt

    # Verify omega Stage-1 -> unified_otf Stage-2 with --freeze-encoder-epochs 1 keeps encoder bitwise equal to pretrain after 1 epoch!
    omega_sup_ckpt = tmp_path / "sup_unified_from_omega.pt"
    omega_state = run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(train_csv),
                "--checkpoint",
                str(omega_sup_ckpt),
                "--pretrained-encoder",
                str(pre_ckpts["omega"]),
                "--psf-head",
                "unified_otf",
                "--encoder-attention",
                "omega",
                "--num-registers",
                "16",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "3",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--freeze-encoder-epochs",
                "1",
                "--grad-accum",
                "4",
                "--epochs",
                "1",
                "--no-probes",
                "--device",
                "cpu",
            ]
        )
    )
    pre_omega_saved = torch.load(pre_ckpts["omega"], map_location="cpu", weights_only=True)
    for k_enc, t_pre in pre_omega_saved["encoder"].items():
        torch.testing.assert_close(omega_state["encoder"][k_enc].cpu(), t_pre.cpu(), rtol=0.0, atol=0.0)

    # 3. Full WSD interleaved Stage-1 -> unified_otf Stage-2 with --tb-logdir, WSD probes, .stable.pt, --branch-from, and --resume!
    def _reload_ea(logdir: Path) -> EventAccumulator:
        ea = EventAccumulator(str(logdir), size_guidance={"images": 0, "scalars": 0})
        ea.Reload()
        return ea

    def _dir_sha256(directory: Path) -> dict[str, str]:
        return {
            p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*"))
            if p.is_file()
        }

    def _unified_train_args(
        ckpt: Path,
        tb_dir: Path,
        *,
        include_head_and_regs: bool = True,
        pretrained: Path | None = None,
        cons_w: float = 0.0,
    ) -> list[str]:
        argv = [
            "psfr",
            "train",
            str(train_csv),
            "--val-manifest",
            str(val_csv),
            "--shape-loss",
            "sg_chi2",
            "--consistency-weight",
            str(cons_w),
            "--dim",
            "16",
            "--decoder-dim",
            "16",
            "--heads",
            "2",
            "--encoder-pairs",
            "1",
            "--psf-depth",
            "1",
            "--frame-chunk",
            "2",
            "--val-queries",
            "4",
            "--grad-accum",
            "2",
            "--epochs",
            "2",
            "--warmup-fraction",
            "0.25",
            "--cooldown-fraction",
            "0.5",
            "--seed",
            "61",
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpt),
            "--tb-logdir",
            str(tb_dir),
        ]
        if include_head_and_regs:
            argv.extend(["--psf-head", "unified_otf", "--num-registers", "16"])
        if pretrained is not None:
            argv.extend(["--pretrained-encoder", str(pretrained)])
        return argv

    u_ckpt = tmp_path / "sup_unified.pt"
    u_tb = tmp_path / "tb_sup_unified"
    assert cli_main(_unified_train_args(u_ckpt, u_tb, pretrained=pre_ckpts["interleaved"])) == 0

    u_saved = torch.load(u_ckpt, map_location="cpu", weights_only=True)
    assert u_saved["settings"]["config"]["psf_head"] == "unified_otf"
    assert u_saved["settings"]["config"]["coherent_fourier_max_cycles"] == 64
    assert u_saved["settings"]["config"]["uncert_polar_rings"] == 9
    assert u_saved["settings"]["config"]["num_registers"] == 16
    assert not any(k.startswith("phase_decoder.") for k in u_saved["model"])

    u_hist = [
        json.loads(line)
        for line in companion_history_path(u_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["global_step"] for r in u_hist] == [0, 1, 2, 3]
    for rec in u_hist:
        assert "veran_phase_anchor" not in rec["train_losses"]
        assert "veran_fov_smooth" not in rec["train_losses"]
        if "layerscale_rms" in rec:
            assert "phase_decoder" not in rec["layerscale_rms"]
            assert {"all", "encoder", "psf_decoder"} <= set(rec["layerscale_rms"])

    ea_u = _reload_ea(u_tb)
    assert ea_u.Tags()["histograms"] == []
    u_scalars = set(ea_u.Tags()["scalars"])
    assert "probe/phase_rms_rad" in u_scalars
    assert "probe/veran_phase_rms_rad" in u_scalars
    assert "model/layerscale_rms_encoder" in u_scalars
    assert "model/layerscale_rms_psf_decoder" in u_scalars
    assert "model/layerscale_rms_phase_decoder" not in u_scalars
    assert "train/loss_veran_phase_anchor" not in u_scalars
    assert "train/loss_veran_fov_smooth" not in u_scalars
    assert SUPERVISED_PROBE_FIGURE_TAG in ea_u.Tags()["images"]

    u_probes_dir = companion_probes_dir(u_ckpt)
    u_probe_files = sorted(u_probes_dir.glob("step_*.npz"))
    assert len(u_probe_files) >= 2
    assert sum(p.stat().st_size for p in u_probe_files) < MAX_PROBES_DIR_BYTES
    tb_p_rms = {e.step: e.value for e in ea_u.Scalars("probe/phase_rms_rad")}
    tb_v_rms = {e.step: e.value for e in ea_u.Scalars("probe/veran_phase_rms_rad")}
    for p_file in u_probe_files:
        assert p_file.stat().st_size <= MAX_PROBE_SNAPSHOT_BYTES
        with np.load(p_file, allow_pickle=False) as pz:
            p_step = int(pz["global_step"].item())
            v_rms = float(pz["veran_phase_rms_rad"].item())
            p_rms = float(pz["phase_rms_rad"].item())
            assert v_rms == pytest.approx(p_rms, rel=0.0, abs=1e-6)
            assert tb_v_rms[p_step] == pytest.approx(tb_p_rms[p_step], rel=0.0, abs=1e-6)

    # 3b. --branch-from <stem>.stable.pt OMITTING --psf-head and --num-registers inherits unified_otf & num_registers=16 cleanly
    #     without mutating parent history, probes, or TensorBoard directory!
    parent_tb_snap = _dir_sha256(u_tb)
    parent_probes_snap = _dir_sha256(u_probes_dir)
    parent_hist_bytes = companion_history_path(u_ckpt).read_bytes()
    u_stable = companion_checkpoint_path(u_ckpt, "stable")
    assert u_stable.is_file()

    br_ckpt = tmp_path / "sup_unified_branch.pt"
    br_tb = tmp_path / "tb_sup_unified_branch"
    assert (
        cli_main(
            _unified_train_args(br_ckpt, br_tb, include_head_and_regs=False, cons_w=0.1)
            + ["--branch-from", str(u_stable)]
        )
        == 0
    )
    assert _dir_sha256(u_tb) == parent_tb_snap
    assert _dir_sha256(u_probes_dir) == parent_probes_snap
    assert companion_history_path(u_ckpt).read_bytes() == parent_hist_bytes

    br_saved = torch.load(br_ckpt, map_location="cpu", weights_only=True)
    assert br_saved["settings"]["config"]["psf_head"] == "unified_otf"
    assert br_saved["settings"]["config"]["num_registers"] == 16
    br_hist = [
        json.loads(line)
        for line in companion_history_path(br_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["global_step"] for r in br_hist] == [0, 1, 2, 3]

    # Conflicting explicit --psf-head or --num-registers on --branch-from raises ValueError
    for bad_extra in (["--psf-head", "pixel_softmax"], ["--psf-head", "veran_otf"], ["--num-registers", "4"]):
        with pytest.raises(ValueError, match="differ"):
            run_psfr_train(
                parse_args(
                    _unified_train_args(
                        tmp_path / "bad_branch.pt",
                        tmp_path / "tb_bad_branch",
                        include_head_and_regs=False,
                    )
                    + ["--branch-from", str(u_stable), *bad_extra]
                )
            )

    # 3c. Mid-epoch SIGUSR1 preemption + --resume (omitting --psf-head and --num-registers on CLI)
    res_ckpt = tmp_path / "sup_unified_resume.pt"
    res_tb = tmp_path / "tb_sup_unified_resume"
    orig_clip = psfr_runners.clip_psfr_grad_norms
    clip_calls = [0]

    def _preempt_after_step0(*c_args, **c_kwargs):  # type: ignore[no-untyped-def]
        clip_calls[0] += 1
        if clip_calls[0] == 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return orig_clip(*c_args, **c_kwargs)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(psfr_runners, "clip_psfr_grad_norms", _preempt_after_step0)
        assert cli_main(_unified_train_args(res_ckpt, res_tb, pretrained=pre_ckpts["interleaved"])) == 0

    mid_saved = torch.load(res_ckpt, map_location="cpu", weights_only=True)
    assert mid_saved["global_step"] == 1
    assert (
        cli_main(
            _unified_train_args(res_ckpt, res_tb, include_head_and_regs=False) + ["--resume"]
        )
        == 0
    )
    res_saved = torch.load(res_ckpt, map_location="cpu", weights_only=True)
    assert res_saved["global_step"] == 4
    assert res_saved["settings"]["config"]["psf_head"] == "unified_otf"
    res_hist = [
        json.loads(line)
        for line in companion_history_path(res_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["global_step"] for r in res_hist] == [0, 1, 2, 3]
    for k_param, t_unint in u_saved["model"].items():
        torch.testing.assert_close(res_saved["model"][k_param], t_unint, rtol=0.0, atol=0.0)

    # 4. psfr calibrate-flux rejects unified_otf checkpoints (in-place, --include-companions, and --output) without mutating files!
    u_bytes_before = u_ckpt.read_bytes()
    u_stable_bytes_before = u_stable.read_bytes()
    cal_out = tmp_path / "should_not_exist_cal.pt"
    for cal_kwargs in (
        {"output": None, "include_companions": False},
        {"output": None, "include_companions": True},
        {"output": cal_out, "include_companions": False},
    ):
        with pytest.raises(ValueError, match="pixel_softmax"):
            run_psfr_calibrate_flux(
                SimpleNamespace(
                    manifest=train_csv,
                    checkpoint=u_ckpt,
                    num_fields=4,
                    chromatic_anchors=2,
                    device="cpu",
                    **cal_kwargs,
                )
            )
    assert u_ckpt.read_bytes() == u_bytes_before
    assert u_stable.read_bytes() == u_stable_bytes_before
    assert not u_ckpt.with_suffix(".pre_fluxcal.pt").exists()
    assert not u_stable.with_suffix(".pre_fluxcal.pt").exists()
    assert not cal_out.exists()

    # 5. Custom optical config inheritance (coherent_fourier_max_cycles, zernike_max_order, uncert_polar_rings, otf_frame_chunk)
    #    on --resume / --branch-from, explicit veran_fov_smooth_weight > 0 parity execution, and legacy pixel_softmax guard!
    custom_u_ckpt = tmp_path / "sup_unified_custom_opt.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=custom_u_ckpt,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=12,
            zernike_max_order=4,
            uncert_polar_rings=5,
            otf_frame_chunk=2,
            num_registers=16,
            veran_fov_smooth_weight=0.02,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=2,
            max_steps=1,
            device="cpu",
            seed=71,
        )
    )
    custom_hist = [
        json.loads(line)
        for line in companion_history_path(custom_u_ckpt).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "veran_fov_smooth" in custom_hist[0]["train_losses"]
    assert math.isfinite(float(custom_hist[0]["train_losses"]["veran_fov_smooth"]))

    # --branch-from via CLI omitting --psf-head, --num-registers, and custom optical kwargs inherits all 5 fields cleanly!
    custom_br_ckpt = tmp_path / "sup_unified_custom_opt_branch.pt"
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(train_csv),
                "--branch-from",
                str(custom_u_ckpt),
                "--checkpoint",
                str(custom_br_ckpt),
                "--no-probes",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "2",
                "--max-steps",
                "2",
                "--seed",
                "71",
                "--device",
                "cpu",
            ]
        )
    )
    custom_br_cfg = torch.load(custom_br_ckpt, map_location="cpu", weights_only=True)["settings"]["config"]
    assert custom_br_cfg["psf_head"] == "unified_otf"
    assert custom_br_cfg["coherent_fourier_max_cycles"] == 12
    assert custom_br_cfg["zernike_max_order"] == 4
    assert custom_br_cfg["uncert_polar_rings"] == 5
    assert custom_br_cfg["otf_frame_chunk"] == 2
    assert custom_br_cfg["num_registers"] == 16

    # Legacy pixel_softmax checkpoint omitting "psf_head" restores as "pixel_softmax" and rejects --psf-head unified_otf
    leg_pix_ckpt = tmp_path / "sup_legacy_pix.pt"
    run_psfr_train(
        parse_args(
            [
                "psfr",
                "train",
                str(train_csv),
                "--checkpoint",
                str(leg_pix_ckpt),
                "--no-probes",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "2",
                "--max-steps",
                "1",
                "--seed",
                "73",
                "--device",
                "cpu",
            ]
        )
    )
    leg_sd = torch.load(leg_pix_ckpt, map_location="cpu", weights_only=True)
    for k_drop in ("psf_head", "coherent_fourier_max_cycles", "zernike_max_order", "uncert_polar_rings", "num_registers"):
        leg_sd["settings"]["config"].pop(k_drop, None)
    torch.save(leg_sd, leg_pix_ckpt)

    with pytest.raises(ValueError, match="differ"):
        run_psfr_train(
            parse_args(
                [
                    "psfr",
                    "train",
                    str(train_csv),
                    "--branch-from",
                    str(leg_pix_ckpt),
                    "--checkpoint",
                    str(tmp_path / "leg_reject_unified.pt"),
                    "--psf-head",
                    "unified_otf",
                    "--no-probes",
                    "--dim",
                    "16",
                    "--decoder-dim",
                    "16",
                    "--heads",
                    "2",
                    "--encoder-pairs",
                    "1",
                    "--phase-depth",
                    "1",
                    "--psf-depth",
                    "1",
                    "--frame-chunk",
                    "2",
                    "--grad-accum",
                    "2",
                    "--max-steps",
                    "2",
                    "--seed",
                    "73",
                    "--device",
                    "cpu",
                ]
            )
        )


def test_unified_otf_lr_range_sobol_sweep_and_polychromatic_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify psfr lr-range, psfr sobol-sweep, and 47-bin + polychromatic_on_axis (52.77 mas/px IRCS) psfr eval on unified_otf."""
    import csv
    import json
    from types import SimpleNamespace
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.cli import main as cli_main, parse_args
    from ultimate_project.evaluation.psfr_eval import analytical_pixel_scale_mas, build_stamp_grid_geometry, run_psfr_eval
    from ultimate_project.models.psfr import UnifiedVeranFieldPSFDecoder
    from ultimate_project.training.psfr_runners import run_psfr_train
    from ultimate_project.training.psfr_sweep import run_psfr_lr_range, run_psfr_sobol_sweep

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for unified_otf sweep and eval tests")

    # 47-bin radial geometry invariant check
    geom128 = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    assert geom128.radial_centers_lam_d.shape == (47,)
    assert geom128.radial_edges_lam_d.shape == (47, 2)

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"ue_tr_{i}",
            pupil,
            seed=4100 + i,
            run_id=f"ue_tr_run_{i}",
            t_steps=2,
            n_fields=8,
            with_probe=False,
        )
        _write_mini_supervised_specula_exposure(
            tmp_path / f"ue_va_{i}",
            pupil,
            seed=4200 + i,
            run_id=f"ue_va_run_{i}",
            t_steps=2,
            n_fields=8,
            with_probe=False,
        )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("exposure_dir\nue_tr_0\nue_tr_1\n", encoding="utf-8")
    val_csv.write_text("exposure_dir\nue_va_0\nue_va_1\n", encoding="utf-8")

    # 1. psfr lr-range --psf-head unified_otf
    eval_dev = str(_best_test_device())
    lrr_dir = tmp_path / "u_lrr"
    lrr_tb = tmp_path / "u_lrr_tb"
    lrr_res = run_psfr_lr_range(
        parse_args(
            [
                "psfr",
                "lr-range",
                str(train_csv),
                "--objective",
                "supervised",
                "--psf-head",
                "unified_otf",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--lr-min",
                "1e-5",
                "--lr-max",
                "1e-3",
                "--lr-test-steps",
                "3",
                "--outdir",
                str(lrr_dir),
                "--tb-logdir",
                str(lrr_tb),
                "--device",
                eval_dev,
            ]
        )
    )
    assert len(lrr_res["records"]) == 3
    assert 0.0 < lrr_res["suggestion"]["lr_low"] <= lrr_res["suggestion"]["lr_high"]
    assert all(float(r["muon_grad_norm"]) > 0.0 and float(r["adamw_grad_norm"]) > 0.0 for r in lrr_res["records"])

    # 2. psfr sobol-sweep --psf-head unified_otf --shape-loss sg_chi2 (default 0.0 parity weights -> zero parity columns)
    sobol_dir = tmp_path / "u_sobol"
    sobol_tb = tmp_path / "u_sobol_tb"
    ranked = run_psfr_sobol_sweep(
        parse_args(
            [
                "psfr",
                "sobol-sweep",
                str(train_csv),
                "--val-manifest",
                str(val_csv),
                "--objective",
                "supervised",
                "--psf-head",
                "unified_otf",
                "--shape-loss",
                "sg_chi2",
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--val-queries",
                "4",
                "--grad-accum",
                "1",
                "--qr-draws",
                "2",
                "--sweep-steps",
                "2",
                "--qr-lr-min",
                "1e-4",
                "--qr-lr-max",
                "1e-3",
                "--outdir",
                str(sobol_dir),
                "--tb-logdir",
                str(sobol_tb),
                "--device",
                eval_dev,
            ]
        )
    )
    assert len(ranked) == 2
    assert all(not r["diverged"] and math.isfinite(float(r["val_loss"])) for r in ranked)
    with (sobol_dir / "traces" / "trial_0000.csv").open("r", newline="", encoding="utf-8") as fh:
        sob_cols = list(csv.DictReader(fh).fieldnames or [])
    assert "veran_phase_anchor_loss" not in sob_cols
    assert "veran_fov_smooth_loss" not in sob_cols

    # 3. Train unified_otf checkpoint via --sobol-summary and run psfr eval with 52.77 mas/px IRCS --filter-curve + baseline cache!
    u_eval_ckpt = tmp_path / "unified_for_eval.pt"
    assert (
        cli_main(
            [
                "psfr",
                "train",
                str(train_csv),
                "--checkpoint",
                str(u_eval_ckpt),
                "--psf-head",
                "unified_otf",
                "--shape-loss",
                "sg_chi2",
                "--sobol-summary",
                str(sobol_dir / "psfr_sobol_summary.csv"),
                "--dim",
                "16",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--psf-depth",
                "1",
                "--frame-chunk",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "1",
                "--no-probes",
                "--device",
                eval_dev,
            ]
        )
        == 0
    )

    ircs_npz = tmp_path / "ircs_52p77.npz"
    np.savez(
        ircs_npz,
        wavelengths_nm=np.array([1170.0, 1210.0, 1250.0, 1290.0, 1330.0], dtype=np.float64),
        throughput=np.array([0.2, 0.8, 1.0, 0.8, 0.2], dtype=np.float64),
        pixel_scale_mas=np.float64(52.77),
        pixel_integration=np.bool_(True),
        name=np.asarray("ircs_j_52p77"),
    )

    eval_out = tmp_path / "eval_unified_1r"
    eval_tb = tmp_path / "tb_eval_unified_1r"
    base_cache = tmp_path / "mean_psf_cache.npz"

    oa_calls_eval = 0
    orig_u_oa = UnifiedVeranFieldPSFDecoder.decode_on_axis_phase

    def _spy_eval_oa(self: UnifiedVeranFieldPSFDecoder, *a: object, **kw: object):  # type: ignore[no-untyped-def]
        nonlocal oa_calls_eval
        oa_calls_eval += 1
        return orig_u_oa(self, *a, **kw)  # type: ignore[arg-type]

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(UnifiedVeranFieldPSFDecoder, "decode_on_axis_phase", _spy_eval_oa)
        summary = run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=u_eval_ckpt,
                output_dir=eval_out,
                train_manifest=train_csv,
                baseline_cache=base_cache,
                tb_logdir=eval_tb,
                filter_curve=[ircs_npz],
                check_gt_propagation=True,
                save_predictions=True,
                query_chunk=8,
                frame_chunk=2,
                device=eval_dev,
            )
        )
    # Zero extra decode_on_axis_phase pass during run_psfr_eval because (0, 0) is in chunk 0!
    assert oa_calls_eval == 0
    assert base_cache.is_file()
    assert summary["model"]["psf_head"] == "unified_otf"
    assert "polychromatic_on_axis" in summary
    poly_by_filt = summary["polychromatic_on_axis"]["by_filter"]
    assert set(poly_by_filt) == {"IRCS_J", "IRCS_H", "IRCS_Kp", "ircs_j_52p77"}
    assert poly_by_filt["ircs_j_52p77"]["pixel_scale_mas"] == pytest.approx(52.77)
    assert poly_by_filt["ircs_j_52p77"]["undersampled"] is True
    for filt_name, f_rep in poly_by_filt.items():
        for k_m in ("hellinger", "mtf_rel_error", "flux_abs_error", "strehl", "fwhm_mas"):
            assert math.isfinite(float(f_rep[k_m])), f"Non-finite {k_m} on {filt_name}"

    with np.load(eval_out / "metrics.npz", allow_pickle=False) as m_npz:
        assert m_npz["radial_bin_centers_lam_d"].shape == (47,)
        assert m_npz["model_radial_dex_by_band_zone"].shape[-1] == 47
        assert list(m_npz["polychromatic_filter_names"].tolist()) == ["IRCS_J", "IRCS_H", "IRCS_Kp", "ircs_j_52p77"]

    ea_ev = EventAccumulator(str(eval_tb), size_guidance={"images": 0, "scalars": 0})
    ea_ev.Reload()
    ev_scalars = set(ea_ev.Tags()["scalars"])
    assert "eval/polychromatic/overall/hellinger" in ev_scalars
    assert "eval/polychromatic/ircs_j_52p77/hellinger" in ev_scalars


@pytest.mark.ddp
def test_psfr_eval_polychromatic_unified_otf_two_rank_gloo_ddp_parity(tmp_path: Path) -> None:
    """1-rank vs 2-rank gloo DDP parity (rtol=1e-6, atol=1e-7) for unified_otf wide-field + 52.77 mas/px polychromatic eval."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import torch.multiprocessing as mp
    from ultimate_project.evaluation import run_psfr_eval
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for unified_otf DDP eval parity test")

    port = _require_loopback_tcp_port()

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    for i in range(2):
        _write_mini_supervised_specula_exposure(
            tmp_path / f"ud_tr_{i}",
            pupil,
            seed=4500 + i,
            run_id=f"ud_tr_run_{i}",
            t_steps=2,
            n_fields=8,
            with_probe=False,
        )
        _write_mini_supervised_specula_exposure(
            tmp_path / f"ud_va_{i}",
            pupil,
            seed=4600 + i,
            run_id=f"ud_va_run_{i}",
            t_steps=2,
            n_fields=8,
            with_probe=False,
        )
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("exposure_dir\nud_tr_0\nud_tr_1\n", encoding="utf-8")
    val_csv.write_text("exposure_dir\nud_va_0\nud_va_1\n", encoding="utf-8")

    ckpt = tmp_path / "unified_ddp.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=37,
        )
    )
    ircs_npz = tmp_path / "ddp_ircs_52p77.npz"
    np.savez(
        ircs_npz,
        wavelengths_nm=np.array([1180.0, 1250.0, 1320.0], dtype=np.float64),
        throughput=np.array([0.4, 1.0, 0.4], dtype=np.float64),
        pixel_scale_mas=np.float64(52.77),
        pixel_integration=np.bool_(True),
        name=np.asarray("ddp_ircs_52p77"),
    )

    out_1r = tmp_path / "eval_unified_1r"
    tb_1r = tmp_path / "tb_unified_1r"
    cache_1r = tmp_path / "cache_1r.npz"
    summary_1r = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=train_csv,
            baseline_cache=cache_1r,
            tb_logdir=tb_1r,
            filter_curve=[ircs_npz],
            check_gt_propagation=False,
            save_predictions=False,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )

    out_2r = tmp_path / "eval_unified_2r"
    tb_2r_root = tmp_path / "tb_unified_2r"
    cache_2r = tmp_path / "cache_2r.npz"
    ddp_args: dict[str, object] = dict(
        manifest=val_csv,
        checkpoint=ckpt,
        output_dir=out_2r,
        train_manifest=train_csv,
        baseline_cache=cache_2r,
        filter_curve=[ircs_npz],
        check_gt_propagation=False,
        save_predictions=False,
        query_chunk=8,
        frame_chunk=2,
        device="cpu",
    )
    mp.spawn(_ddp_psfr_eval_tb_worker, args=(2, port, ddp_args, tb_2r_root), nprocs=2, join=True)

    summary_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    assert summary_2r["model"]["psf_head"] == "unified_otf"
    assert summary_2r["model"]["phase"]["phase_rms_rad"] == pytest.approx(
        summary_1r["model"]["phase"]["phase_rms_rad"], rel=1e-6, abs=1e-7
    )
    assert summary_2r["model"]["psf"]["overall"]["hellinger"] == pytest.approx(
        summary_1r["model"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
    )
    assert summary_2r["baseline"]["psf"]["overall"]["hellinger"] == pytest.approx(
        summary_1r["baseline"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
    )
    for fname in ("IRCS_J", "IRCS_H", "IRCS_Kp", "ddp_ircs_52p77"):
        for pk in (
            "hellinger",
            "hellinger_super_nyquist_wings",
            "radial_dex_core",
            "radial_dex_ao_control",
            "radial_dex_super_nyquist_wings",
            "mtf_rel_error",
            "flux_abs_error",
            "centroid_error_mas",
        ):
            assert summary_2r["polychromatic_on_axis"]["by_filter"][fname][pk] == pytest.approx(
                summary_1r["polychromatic_on_axis"]["by_filter"][fname][pk], rel=1e-6, abs=1e-7
            )
    assert (tb_2r_root / "rank_0").is_dir() and list((tb_2r_root / "rank_0").glob("events.out.tfevents.*"))
    assert not (tb_2r_root / "rank_1").exists()


def test_resolve_long_psf_exposure_ref_zero_untar_index_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.1: O(1) zero-rescan .tar byte-offset long_psf lookup, un-indexed fallbacks, and silent None."""
    import json
    import warnings
    import numpy as np
    import ultimate_project.data.specula as specula_mod
    from ultimate_project.cli import main as cli_main
    from ultimate_project.data import resolve_long_psf_exposure_ref
    from ultimate_project.data.specula import (
        coerce_exposure_ref,
        exposure_field_catalog,
        exposure_meta,
        exposure_psf_stamps,
        read_supervised_exposures,
    )

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0

    # 1. Indexed .tar observations -> O(1) byte-offset lookup without calling scan_tar_shard!
    obs_root = tmp_path / "obs_indexed"
    for k in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"long_idx_run_{k}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[9.0, 14.0],
            num_windows=2,
            t_steps=3,
            modes=702,
            n_fields=8,
            seed=9100 + k,
            include_long_exposures=True,
        )
    idx_dir = tmp_path / "idx_with_long"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    val_refs = read_supervised_exposures(idx_dir / "val.csv")
    assert len(val_refs) == 2

    def _forbid_tar_scan(*_a: object, **_kw: object) -> object:
        raise AssertionError("scan_tar_shard must not be called when obs_stats_and_offsets.npz is present")

    monkeypatch.setattr(specula_mod, "scan_tar_shard", _forbid_tar_scan)
    long_ref = resolve_long_psf_exposure_ref(val_refs[0])
    assert long_ref is not None
    assert long_ref.kind == "tar"
    assert long_ref.arrays is not None and "psf_j.npy" in long_ref.arrays and "psf_k.npy" in long_ref.arrays
    assert long_ref.blobs is not None and "meta.json" in long_ref.blobs
    long_meta = exposure_meta(long_ref)
    assert long_meta["sample_kind"] == "long_psf"
    assert long_meta["run_id"] == coerce_exposure_ref(val_refs[0]).run_id
    assert int(long_meta["n_frames"]) == 6  # type: ignore[arg-type]
    lj, lk = exposure_psf_stamps(long_ref)
    assert lj.shape == (8, 128, 128) and lk.shape == (8, 128, 128)
    fids, fxy = exposure_field_catalog(long_ref)
    assert len(fids) == 8 and fxy.shape == (8, 2)
    # Second window of the same run_id resolves the exact same long_psf sample key
    long_ref_w1 = resolve_long_psf_exposure_ref(val_refs[1])
    assert long_ref_w1 is not None and long_ref_w1.sample_key == long_ref.sample_key
    monkeypatch.undo()

    # 2. Un-indexed .tar shard without obs_stats_and_offsets.npz -> sibling <dataset_dir>/long_exposures fallback
    obs_unindexed = tmp_path / "obs_unindexed"
    _write_synthetic_specula_obs_tree(
        obs_unindexed / "obs_000000",
        pupil_f64,
        run_id="unidx_tar_run",
        campaign="reference_profile",
        profile_ids=["good"],
        observation_index=0,
        zenith_angle_deg=0.0,
        wind_speed_scale=1.0,
        wind_speed_m_s=[10.0],
        num_windows=2,
        t_steps=2,
        modes=702,
        n_fields=8,
        seed=9150,
        include_long_exposures=True,
    )
    unidx_win_ref = coerce_exposure_ref(
        f"{obs_unindexed / 'obs_000000' / 'dataset' / 'data-000000.tar'}#unidx_tar_run_000000"
    )
    assert unidx_win_ref.index_file is None
    unidx_long = resolve_long_psf_exposure_ref(unidx_win_ref)
    assert unidx_long is not None and unidx_long.kind == "tar"
    assert exposure_meta(unidx_long)["sample_kind"] == "long_psf"

    # 3. Un-indexed loose directory layouts: <dataset_dir>/window_0000 and <dataset_dir>/short_exposures/window_0000
    for use_short_subdir in (False, True):
        ds_dir = tmp_path / f"loose_ds_{int(use_short_subdir)}"
        win_parent = (ds_dir / "short_exposures") if use_short_subdir else ds_dir
        win_dir = win_parent / "window_0000"
        _write_mini_supervised_specula_exposure(
            win_dir,
            torch.from_numpy(pupil_f64.astype(np.float32)),
            seed=9200 + int(use_short_subdir),
            run_id=f"loose_run_{int(use_short_subdir)}",
            t_steps=2,
            n_fields=6,
            with_probe=False,
        )
        # Before long_exposures exists -> returns None with zero UserWarnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert resolve_long_psf_exposure_ref(win_dir) is None
            assert [w for w in caught if issubclass(w.category, UserWarning)] == []

        long_dir = ds_dir / "long_exposures"
        long_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("field_ids.npy", "field_xy_arcsec.npy", "psf_j.npy", "psf_k.npy"):
            np.save(long_dir / fn, np.load(win_dir / fn))
        (long_dir / "meta.json").write_text(
            json.dumps(
                {
                    "run_id": f"loose_run_{int(use_short_subdir)}",
                    "sample_kind": "long_psf",
                    "n_frames": 2,
                }
            ),
            encoding="utf-8",
        )
        resolved_dir = resolve_long_psf_exposure_ref(win_dir)
        assert resolved_dir is not None and resolved_dir.kind == "dir"
        assert exposure_meta(resolved_dir)["sample_kind"] == "long_psf"

    # 4. Indexed dataset WITHOUT long_exposures -> returns None with zero UserWarnings
    obs_no_long = tmp_path / "obs_no_long"
    for k in range(3):
        _write_synthetic_specula_obs_tree(
            obs_no_long / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"nolong_run_{k}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[9.0],
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=9300 + k,
            include_long_exposures=False,
        )
    idx_no_long = tmp_path / "idx_no_long"
    assert cli_main(["psfr", "index", str(obs_no_long), "--output-dir", str(idx_no_long)]) == 0
    val_no_long = read_supervised_exposures(idx_no_long / "val.csv")
    with warnings.catch_warnings(record=True) as caught_idx:
        warnings.simplefilter("always")
        assert resolve_long_psf_exposure_ref(val_no_long[0]) is None
        assert [w for w in caught_idx if issubclass(w.category, UserWarning)] == []


def test_psfr_eval_single_pass_10s_stacking_ircs_filters_and_probes_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.2: Single-pass 0.2s + 10.0s run_id stacking, IRCS J/H/Kp 20.57 mas/px defaults, and probes compat."""
    import csv
    import json
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    import numpy as np
    from ultimate_project.cli import main as cli_main
    from ultimate_project.data.specula import (
        coerce_exposure_ref,
        exposure_field_catalog,
        exposure_psf_stamps,
        exposure_pupil,
        exposure_residual_phase,
        read_supervised_exposures,
        resolve_long_psf_exposure_ref,
    )
    from ultimate_project.evaluation.psfr_eval import (
        analytical_pixel_scale_mas,
        build_stamp_grid_geometry,
        evaluate_phase_window,
        evaluate_psf_stamp_batch,
        run_psfr_eval,
    )
    from ultimate_project.models import PSFReconstructionTransformer
    from ultimate_project.optics.propagation import calibrated_amplitude
    from ultimate_project.training.psfr_losses import normalize_psf_stamps
    from ultimate_project.optics import IRCS_20MAS_PIXEL_SCALE_MAS
    from ultimate_project.training import run_psfr_train
    from ultimate_project.training.psfr_telemetry import render_supervised_probe_figure

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for supervised PSFR train/eval tests")

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0

    obs_root = tmp_path / "obs_10s"
    # Build 2 reference_profile + 2 intermediate_profile observations with W=3 windows x 2 frames = 6 frames/obs
    for k in range(2):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"s10_ref_{k}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[9.0, 14.0],
            num_windows=3,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=9400 + k,
            include_long_exposures=True,
        )
        _write_synthetic_specula_obs_tree(
            obs_root / "intermediate" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"s10_inter_{k}",
            campaign="intermediate_profile",
            profile_ids=["good", "moderate"],
            observation_index=k,
            zenith_angle_deg=15.0,
            wind_speed_scale=1.1,
            wind_speed_m_s=[11.0, 16.0],
            interpolation_alpha=0.3 + 0.4 * k,
            num_windows=3,
            t_steps=2,
            modes=702,
            n_fields=18,
            seed=9450 + k,
            include_long_exposures=True,
        )
    idx_dir = tmp_path / "idx_10s"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0

    # Partition the 4 indexed observations into 2 train runs (1 ref + 1 inter) and 2 val runs (1 ref + 1 inter)
    all_rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    for split_csv in ("train.csv", "val.csv", "test.csv"):
        p_csv = idx_dir / split_csv
        if p_csv.is_file():
            with p_csv.open(newline="", encoding="utf-8") as fh:
                rdr = csv.DictReader(fh)
                if not fieldnames and rdr.fieldnames:
                    fieldnames = list(rdr.fieldnames)
                all_rows.extend(list(rdr))

    train_rids = {"s10_ref_0", "s10_inter_0"}
    val_rids = {"s10_ref_1", "s10_inter_1"}
    train_rows = [r for r in all_rows if r["run_id"] in train_rids]
    val_rows_grouped = [r for r in all_rows if r["run_id"] in val_rids]
    assert len(train_rows) == 6 and len(val_rows_grouped) == 6

    # Interleave & permute window_index order in val_csv to test O(1) run_id grouping + 0.2s exp_idx restoration!
    ref_w = {int(r["window_index"]): r for r in val_rows_grouped if r["run_id"] == "s10_ref_1"}
    int_w = {int(r["window_index"]): r for r in val_rows_grouped if r["run_id"] == "s10_inter_1"}
    val_rows = [ref_w[2], int_w[0], ref_w[0], int_w[2], ref_w[1], int_w[1]]

    train_csv = idx_dir / "train_2obs.csv"
    val_csv = idx_dir / "val_2obs_interleaved.csv"
    for out_csv, rows_to_write in ((train_csv, train_rows), (val_csv, val_rows)):
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_to_write)

    val_refs = [coerce_exposure_ref(r) for r in read_supervised_exposures(val_csv)]
    pupil_np = calibrated_amplitude(exposure_pupil(val_refs[0])).numpy()
    fids_ref, fxy_ref = exposure_field_catalog(val_refs[0])
    j_mas = analytical_pixel_scale_mas(1250.0, pupil_diameter_px=256, fft_size=512)
    k_mas = analytical_pixel_scale_mas(2200.0, pupil_diameter_px=256, fft_size=512)
    dl_peak = float((pupil_np.astype(np.float64).sum() ** 2) / ((512.0 ** 2) * np.square(pupil_np.astype(np.float64)).sum()))
    geom_128 = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)

    eval_dev = str(_best_test_device())
    orig_encode = PSFReconstructionTransformer.encode
    for head in ("pixel_softmax", "veran_otf", "unified_otf"):
        ckpt = tmp_path / f"ckpt_{head}.pt"
        run_psfr_train(
            SimpleNamespace(
                manifest=train_csv,
                val_manifest=None,
                checkpoint=ckpt,
                no_probes=True,
                psf_head=head,
                coherent_fourier_max_cycles=16,
                uncert_polar_rings=5,
                dim=16,
                decoder_dim=16,
                heads=2,
                encoder_pairs=1,
                phase_depth=1,
                psf_depth=1,
                frame_chunk=2,
                grad_accum=2,
                max_steps=1,
                device=eval_dev,
                seed=61,
            )
        )

        encode_calls = 0

        def _spy_encode(self: PSFReconstructionTransformer, *a: object, **kw: object) -> torch.Tensor:
            nonlocal encode_calls
            encode_calls += 1
            return orig_encode(self, *a, **kw)  # type: ignore[arg-type]

        monkeypatch.setattr(PSFReconstructionTransformer, "encode", _spy_encode)
        eval_dir = tmp_path / f"eval_{head}"
        summary = run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=ckpt,
                output_dir=eval_dir,
                train_manifest=train_csv,
                baseline_cache=tmp_path / "base_cache.npz",
                tb_logdir=None,
                filter_curve=None,
                check_gt_propagation=False,
                save_predictions=True,
                require_long_exposures=True,
                query_chunk=16,
                frame_chunk=2,
                device=eval_dev,
            )
        )
        monkeypatch.setattr(PSFReconstructionTransformer, "encode", orig_encode)

        # Strictly single-pass: each of the 6 short-exposure windows was encoded exactly ONCE!
        assert encode_calls == 6

        # 0.2s top-level schema & manifest exp_idx order preserved
        assert summary["num_exposures"] == 6
        with np.load(eval_dir / "metrics.npz", allow_pickle=False) as mz02:
            assert list(mz02["run_ids"].tolist()) == [r["run_id"] for r in val_rows]
            assert mz02["model_hellinger"].shape == (6, 18, 2)
            assert mz02["baseline_hellinger"].shape == (6, 18, 2)

        # 10.0s summary, metrics_10s.npz, and probe_10s.npz validation
        assert "long_exposure_10s" in summary
        long_sec = summary["long_exposure_10s"]
        assert long_sec["num_observations"] == 2
        assert long_sec["num_exposures"] == 2
        assert long_sec["total_frames_per_observation"] == 6
        assert long_sec["exposure_duration_s"] == pytest.approx(6 * 0.002)
        assert long_sec["ground_truth_source"] == "long_exposures"
        assert long_sec["window_vs_long_psf_max_l1"] <= 1e-5
        assert set(long_sec["by_campaign"].keys()) == {"reference_profile", "intermediate_profile"}
        assert "baseline" in long_sec and "psf" in long_sec["baseline"]

        assert (eval_dir / "metrics_10s.npz").is_file()
        assert (eval_dir / "probe_10s.npz").is_file()
        with np.load(eval_dir / "metrics_10s.npz", allow_pickle=False) as mz10:
            # First-appearance run_id order in val_rows is ["s10_ref_1", "s10_inter_1"]
            assert list(mz10["run_ids"].tolist()) == ["s10_ref_1", "s10_inter_1"]
            assert list(mz10["campaigns"].tolist()) == ["reference_profile", "intermediate_profile"]
            assert list(mz10["n_frames"].tolist()) == [6, 6]
            assert list(mz10["num_windows"].tolist()) == [3, 3]
            assert mz10["model_hellinger"].shape == (2, 18, 2)
            assert mz10["baseline_hellinger"].shape == (2, 18, 2)
            assert mz10["target_flux"].shape == (2, 18, 2)

            if head == "pixel_softmax":
                assert "polychromatic_on_axis" not in summary
                assert "polychromatic_on_axis" not in long_sec
                assert "polychromatic_filter_names" not in mz10.files
            else:
                poly_10 = long_sec["polychromatic_on_axis"]
                assert poly_10["filters"] == ["IRCS_J", "IRCS_H", "IRCS_Kp"]
                for fn in ("IRCS_J", "IRCS_H", "IRCS_Kp"):
                    assert poly_10["by_filter"][fn]["pixel_scale_mas"] == pytest.approx(IRCS_20MAS_PIXEL_SCALE_MAS)
                    assert poly_10["by_filter"][fn]["count"] == 2
                assert poly_10["by_filter"]["IRCS_J"]["undersampled"] is True
                assert poly_10["by_filter"]["IRCS_H"]["undersampled"] is False
                assert poly_10["by_filter"]["IRCS_Kp"]["undersampled"] is False
                assert list(mz10["polychromatic_filter_names"].tolist()) == ["IRCS_J", "IRCS_H", "IRCS_Kp"]
                assert mz10["polychromatic_hellinger"].shape == (2, 3)
                assert mz10["polychromatic_radial_bin_centers_lam_d_by_filter"].shape[0] == 3
                assert mz10["polychromatic_mtf_bin_centers_u_norm_by_filter"].shape[0] == 3
                assert mz10["polychromatic_mtf_rel_error_curve_by_filter"].shape[0] == 3

            # Independent analytical 10s stamp & 6-frame concatenated phase verification for obs 0 ("s10_ref_1")
            pred_files = sorted((eval_dir / "predictions").glob("*.npz"))
            assert len(pred_files) == 6
            obs0_exp_indices = [0, 2, 4]  # chronological windows (w0=idx 2, w1=idx 4, w2=idx 0)
            obs0_chron = [2, 4, 0]
            stack_j = np.zeros((18, 128, 128), dtype=np.float64)
            stack_k = np.zeros((18, 128, 128), dtype=np.float64)
            pred_phases_cat: list[np.ndarray] = []
            gt_phases_cat: list[np.ndarray] = []
            for e_i in obs0_chron:
                with np.load(pred_files[e_i], allow_pickle=False) as pz:
                    stack_j += 2.0 * pz["psf_j"].astype(np.float64)
                    stack_k += 2.0 * pz["psf_k"].astype(np.float64)
                    pred_phases_cat.append(pz["phase_j_rad"].astype(np.float64))
                gt_phases_cat.append(exposure_residual_phase(val_refs[e_i], dtype=np.float64))
            assert set(obs0_exp_indices) == set(obs0_chron)
            stack_pred_0 = np.stack((stack_j / 6.0, stack_k / 6.0), axis=1).reshape(-1, 128, 128)

            long_ref_0 = resolve_long_psf_exposure_ref(val_refs[2])
            assert long_ref_0 is not None
            lj0, lk0 = exposure_psf_stamps(long_ref_0, dtype=np.float64)
            long_true_0 = np.stack(
                (
                    normalize_psf_stamps(torch.from_numpy(lj0), n_frames=6).numpy(),
                    normalize_psf_stamps(torch.from_numpy(lk0), n_frames=6).numpy(),
                ),
                axis=1,
            ).reshape(-1, 128, 128)
            manual_bm = evaluate_psf_stamp_batch(
                stack_pred_0,
                long_true_0,
                pixel_scales_mas=np.broadcast_to(np.array([[j_mas, k_mas]], dtype=np.float64), (18, 2)).reshape(-1),
                geometry=geom_128,
                dl_peaks=dl_peak,
            )
            np.testing.assert_allclose(
                mz10["model_hellinger"][0],
                np.asarray(manual_bm["hellinger"]).reshape(18, 2),
                rtol=1e-6,
                atol=1e-7,
            )
            manual_phase = evaluate_phase_window(
                np.concatenate(pred_phases_cat, axis=0),
                np.concatenate(gt_phases_cat, axis=0),
                pupil_np,
            )
            assert float(mz10["phase_rms_rad"][0]) == pytest.approx(manual_phase["phase_rms_rad"], rel=1e-6, abs=1e-6)
            assert float(mz10["signed_piston_rad"][0]) == pytest.approx(
                manual_phase["signed_piston_rad"], rel=1e-6, abs=1e-6
            )
            assert float(mz10["abs_piston_rad"][0]) == pytest.approx(manual_phase["abs_piston_rad"], rel=1e-6, abs=1e-6)

        # probe_10s.npz schema, midpoint window (w_mid = 3 // 2 = 1 -> val_refs[4]), and figure rendering
        with np.load(eval_dir / "probe_10s.npz", allow_pickle=False) as pr10:
            assert str(pr10["probe_kind"].item()) == "long_exposure_10s"
            assert str(pr10["run_id"].item()) == "s10_ref_1"
            assert int(pr10["num_windows"].item()) == 3
            assert int(pr10["n_frames"].item()) == 6
            assert pr10["selected_field_ids"].shape == (16,)
            assert float(pr10["phase_rms_rad"].item()) == pytest.approx(manual_phase["phase_rms_rad"], rel=1e-5, abs=1e-5)
            if head == "pixel_softmax":
                assert "veran_phase_rms_rad" not in pr10.files
            else:
                assert "veran_phase_rms_rad" in pr10.files
                assert math.isfinite(float(pr10["veran_phase_rms_rad"].item()))
            fig = render_supervised_probe_figure({k: pr10[k] for k in pr10.files})
            plt.close(fig)

        # Verify psfr probes --eval-metrics compatibility on pixel_softmax
        if head == "pixel_softmax":
            probes_out = tmp_path / "probes_compat"
            assert (
                cli_main(
                    [
                        "psfr",
                        "probes",
                        "--checkpoint",
                        str(ckpt),
                        "--manifest",
                        str(val_csv),
                        "--eval-metrics",
                        str(eval_dir),
                        "--max-stack-windows",
                        "2",
                        "--output-dir",
                        str(probes_out),
                        "--device",
                        eval_dev,
                    ]
                )
                == 0
            )
            bm = json.loads((probes_out / "bundle_manifest.json").read_text(encoding="utf-8"))
            assert bm["available_ablations"]["eval_metrics"] is True
            assert len(fids_ref) == 18 and fxy_ref.shape == (18, 2)


def test_psfr_eval_long_exposures_validation_errors_and_silent_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.2: Fail-fast ValueErrors on partial/mixed/mismatched long_exposures, silent skip, and DDP error gather."""
    import io
    import json
    import tarfile
    import warnings
    from types import SimpleNamespace
    import numpy as np
    import ultimate_project.evaluation.psfr_eval as psfr_eval_mod
    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for supervised PSFR validation error tests")

    pupil = torch.zeros(256, 256, dtype=torch.float32)
    pupil[0:16, 0:16] = 1.0
    pupil_f64 = pupil.numpy().astype(np.float64)

    # Train a miniature checkpoint on 1 loose exposure
    tr_dir = tmp_path / "tr_0"
    _write_mini_supervised_specula_exposure(
        tr_dir, pupil, seed=9500, run_id="tr_run_0", t_steps=2, n_fields=8, with_probe=False
    )
    train_csv = tmp_path / "train.csv"
    train_csv.write_text("exposure_dir\ntr_0\n", encoding="utf-8")
    ckpt = tmp_path / "ckpt_val_err.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="pixel_softmax",
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=71,
        )
    )

    # Case (c): Zero observations have long_exposures -> silent skip by default, ValueError with --require-long-exposures
    va_nolong = tmp_path / "va_nolong"
    _write_mini_supervised_specula_exposure(
        va_nolong, pupil, seed=9501, run_id="va_nolong_run", t_steps=2, n_fields=8, with_probe=False
    )
    val_nolong_csv = tmp_path / "val_nolong.csv"
    val_nolong_csv.write_text("exposure_dir\nva_nolong\n", encoding="utf-8")

    out_skip = tmp_path / "out_silent_skip"
    with warnings.catch_warnings(record=True) as caught_skip:
        warnings.simplefilter("always")
        sum_skip = run_psfr_eval(
            SimpleNamespace(
                manifest=val_nolong_csv,
                checkpoint=ckpt,
                output_dir=out_skip,
                device="cpu",
            )
        )
        assert [w for w in caught_skip if issubclass(w.category, UserWarning)] == []
    assert "long_exposure_10s" not in sum_skip
    assert (out_skip / "summary.json").is_file()
    assert (out_skip / "metrics.npz").is_file()
    assert not (out_skip / "metrics_10s.npz").exists()
    assert not (out_skip / "probe_10s.npz").exists()

    with pytest.raises(ValueError, match="--require-long-exposures"):
        cli_main(
            [
                "psfr",
                "eval",
                str(val_nolong_csv),
                "--checkpoint",
                str(ckpt),
                "--output-dir",
                str(tmp_path / "out_req_fail"),
                "--require-long-exposures",
                "--device",
                "cpu",
            ]
        )

    # Build 2 un-indexed observations with long_exposures to test Cases (a), (b), and (d)
    obs_a = tmp_path / "obs_a"
    obs_b = tmp_path / "obs_b"
    _write_synthetic_specula_obs_tree(
        obs_a,
        pupil_f64,
        run_id="err_run_a",
        campaign="reference_profile",
        profile_ids=["good"],
        observation_index=0,
        zenith_angle_deg=0.0,
        wind_speed_scale=1.0,
        wind_speed_m_s=[9.0],
        num_windows=2,
        t_steps=2,
        modes=702,
        n_fields=8,
        seed=9510,
        include_long_exposures=True,
    )
    _write_synthetic_specula_obs_tree(
        obs_b,
        pupil_f64,
        run_id="err_run_b",
        campaign="reference_profile",
        profile_ids=["good"],
        observation_index=1,
        zenith_angle_deg=0.0,
        wind_speed_scale=1.0,
        wind_speed_m_s=[9.0],
        num_windows=2,
        t_steps=2,
        modes=702,
        n_fields=8,
        seed=9520,
        include_long_exposures=False,
    )

    # Case (a): Partial window manifest (only window 0 of obs_a -> 2 frames != long_exposures n_frames=4)
    partial_csv = tmp_path / "partial.csv"
    partial_csv.write_text(
        f"exposure_dir\n{obs_a / 'dataset' / 'data-000000.tar'}#err_run_a_000000\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Stacked window frame count"):
        run_psfr_eval(SimpleNamespace(manifest=partial_csv, checkpoint=ckpt, output_dir=tmp_path / "e_a", device="cpu"))

    # Case (b): Mixed availability (obs_a has long_exposures, obs_b lacks long_exposures) -> names missing run_id
    mixed_csv = tmp_path / "mixed.csv"
    mixed_csv.write_text(
        "exposure_dir\n"
        f"{obs_a / 'dataset' / 'data-000000.tar'}#err_run_a_000000\n"
        f"{obs_a / 'dataset' / 'data-000001.tar'}#err_run_a_000001\n"
        f"{obs_b / 'dataset' / 'data-000000.tar'}#err_run_b_000000\n"
        f"{obs_b / 'dataset' / 'data-000001.tar'}#err_run_b_000001\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="err_run_b"):
        run_psfr_eval(SimpleNamespace(manifest=mixed_csv, checkpoint=ckpt, output_dir=tmp_path / "e_b", device="cpu"))

    # Case (d): Mismatched long_exposures meta.json["run_id"] AND mismatched field_ids
    full_a_csv = tmp_path / "full_a.csv"
    full_a_csv.write_text(
        "exposure_dir\n"
        f"{obs_a / 'dataset' / 'data-000000.tar'}#err_run_a_000000\n"
        f"{obs_a / 'dataset' / 'data-000001.tar'}#err_run_a_000001\n",
        encoding="utf-8",
    )
    long_tar_a = obs_a / "dataset" / "long_exposures" / "data-000000.tar"
    orig_long_bytes = long_tar_a.read_bytes()

    def _rewrite_long_tar(
        override_run_id: str,
        override_fids: np.ndarray | None = None,
        override_psfj: np.ndarray | None = None,
    ) -> None:
        members: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(orig_long_bytes), mode="r:") as tf_in:
            for m in tf_in.getmembers():
                fobj = tf_in.extractfile(m)
                assert fobj is not None
                members[m.name] = fobj.read()
        meta_k = next(k for k in members if k.endswith(".meta.json"))
        meta_d = json.loads(members[meta_k].decode("utf-8"))
        meta_d["run_id"] = override_run_id
        members[meta_k] = json.dumps(meta_d).encode("utf-8")
        if override_fids is not None:
            fid_k = next(k for k in members if k.endswith(".field_ids.npy"))
            members[fid_k] = _npy_bytes_versioned(override_fids)
        if override_psfj is not None:
            psfj_k = next(k for k in members if k.endswith(".psf_j.npy"))
            members[psfj_k] = _npy_bytes_versioned(override_psfj)
        with tarfile.open(long_tar_a, mode="w:") as tf_out:
            for name, payload in members.items():
                ti = tarfile.TarInfo(name=name)
                ti.size = len(payload)
                tf_out.addfile(ti, io.BytesIO(payload))
        ds_json_path = long_tar_a.parent / "dataset.json"
        if ds_json_path.is_file():
            ds_obj = json.loads(ds_json_path.read_text(encoding="utf-8"))
            if isinstance(ds_obj.get("shards"), list) and isinstance(ds_obj["shards"][0], dict):
                ds_obj["shards"][0]["bytes"] = int(long_tar_a.stat().st_size)
                ds_json_path.write_text(json.dumps(ds_obj), encoding="utf-8")

    try:
        _rewrite_long_tar("wrong_run_id_xyz")
        with pytest.raises(ValueError, match="wrong_run_id_xyz"):
            run_psfr_eval(
                SimpleNamespace(manifest=full_a_csv, checkpoint=ckpt, output_dir=tmp_path / "e_d1", device="cpu")
            )

        bad_fids = np.array([-1, 10, 11, 12, 13, 14, 15, 16], dtype=np.int64)
        _rewrite_long_tar("err_run_a", override_fids=bad_fids)
        with pytest.raises(ValueError, match="Field catalog"):
            run_psfr_eval(
                SimpleNamespace(manifest=full_a_csv, checkpoint=ckpt, output_dir=tmp_path / "e_d2", device="cpu")
            )

        # Case (e): DDP-safe error gather when long_exposures stamp shape fails inside _finalize_active_run_accumulator!
        _rewrite_long_tar("err_run_a", override_psfj=np.zeros((8, 64, 64), dtype=np.float32))

        gather_err_calls: list[object] = []

        class _FakeEvalDist:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_initialized() -> bool:
                return True

            @staticmethod
            def barrier() -> None:
                return None

            @staticmethod
            def all_gather_object(out_list: list[object], obj: object) -> None:
                gather_err_calls.append(obj)
                out_list[0] = obj
                out_list[1] = None

        monkeypatch.setattr(
            psfr_eval_mod,
            "setup_distributed",
            lambda _dev: (True, 0, 0, 2, torch.device("cpu")),
        )
        monkeypatch.setattr(psfr_eval_mod, "cleanup_distributed", lambda _d: None)
        monkeypatch.setattr(psfr_eval_mod, "dist", _FakeEvalDist)
        with pytest.raises(ValueError, match="Invalid long_exposures psf_j.npy"):
            run_psfr_eval(
                SimpleNamespace(manifest=full_a_csv, checkpoint=ckpt, output_dir=tmp_path / "e_ddp", device="cpu")
            )
        assert len(gather_err_calls) == 1 and isinstance(gather_err_calls[0], str)
    finally:
        long_tar_a.write_bytes(orig_long_bytes)


def test_psfr_eval_assign_run_id_shards_and_simulated_two_rank_10s_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.2: _assign_run_id_shards greedy balancing + in-process 1-rank vs 2-rank 0.2s & 10s parity."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import ultimate_project.evaluation.psfr_eval as psfr_eval_mod
    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import _assign_run_id_shards, run_psfr_eval
    from ultimate_project.training import run_psfr_train

    # 1. Direct unit test of _assign_run_id_shards greedy balancing & lowest-rank tie-breaking
    groups = [
        ("run_0", [0, 1, 2]),     # 3 windows -> rank 0 (loads: [3, 0])
        ("run_1", [3, 4]),        # 2 windows -> rank 1 (loads: [3, 2])
        ("run_2", [5, 6]),        # 2 windows -> rank 1 (loads: [3, 4])
        ("run_3", [7]),           # 1 window  -> rank 0 (loads: [4, 4])
        ("run_4", [8, 9]),        # 2 windows -> tie [4, 4] -> rank 0 (loads: [6, 4])
    ]
    r_exp_2, r_obs_2 = _assign_run_id_shards(groups, 2)
    assert r_obs_2 == [[0, 3, 4], [1, 2]]
    assert r_exp_2 == [[0, 1, 2, 7, 8, 9], [3, 4, 5, 6]]

    r_exp_3, r_obs_3 = _assign_run_id_shards(groups, 3)
    assert r_obs_3 == [[0], [1, 3], [2, 4]]
    assert sorted(i for sub in r_exp_3 for i in sub) == list(range(10))

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for 2-rank simulated 10s DDP parity test")

    # 2. Build 3 observations (1 train + 2 val with unequal window counts W=3 and W=2) with long_exposures
    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    obs_tr = tmp_path / "sim_tr"
    obs_v0 = tmp_path / "sim_v0"
    obs_v1 = tmp_path / "sim_v1"
    _write_synthetic_specula_obs_tree(
        obs_tr,
        pupil_f64,
        run_id="sim_tr_run",
        campaign="reference_profile",
        profile_ids=["good"],
        observation_index=0,
        zenith_angle_deg=0.0,
        wind_speed_scale=1.0,
        wind_speed_m_s=[9.0],
        num_windows=2,
        t_steps=2,
        modes=702,
        n_fields=8,
        seed=9600,
        include_long_exposures=True,
    )
    _write_synthetic_specula_obs_tree(
        obs_v0,
        pupil_f64,
        run_id="sim_val_0",
        campaign="reference_profile",
        profile_ids=["good"],
        observation_index=1,
        zenith_angle_deg=0.0,
        wind_speed_scale=1.0,
        wind_speed_m_s=[10.0],
        num_windows=3,
        t_steps=2,
        modes=702,
        n_fields=8,
        seed=9610,
        include_long_exposures=True,
    )
    _write_synthetic_specula_obs_tree(
        obs_v1,
        pupil_f64,
        run_id="sim_val_1",
        campaign="intermediate_profile",
        profile_ids=["good", "moderate"],
        observation_index=2,
        zenith_angle_deg=15.0,
        wind_speed_scale=1.1,
        wind_speed_m_s=[12.0],
        interpolation_alpha=0.5,
        num_windows=2,
        t_steps=2,
        modes=702,
        n_fields=8,
        seed=9620,
        include_long_exposures=True,
    )
    train_csv = tmp_path / "sim_train.csv"
    train_csv.write_text(
        "exposure_dir\n"
        f"{obs_tr / 'dataset' / 'data-000000.tar'}#sim_tr_run_000000\n"
        f"{obs_tr / 'dataset' / 'data-000001.tar'}#sim_tr_run_000001\n",
        encoding="utf-8",
    )
    val_csv = tmp_path / "sim_val.csv"
    val_csv.write_text(
        "exposure_dir\n"
        f"{obs_v0 / 'dataset' / 'data-000000.tar'}#sim_val_0_000000\n"
        f"{obs_v0 / 'dataset' / 'data-000001.tar'}#sim_val_0_000001\n"
        f"{obs_v0 / 'dataset' / 'data-000002.tar'}#sim_val_0_000002\n"
        f"{obs_v1 / 'dataset' / 'data-000000.tar'}#sim_val_1_000000\n"
        f"{obs_v1 / 'dataset' / 'data-000001.tar'}#sim_val_1_000001\n",
        encoding="utf-8",
    )

    ckpt = tmp_path / "sim_unified.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=83,
        )
    )

    # 1-rank reference run
    out_1r = tmp_path / "sim_1r"
    base_cache = tmp_path / "sim_base.npz"
    sum_1r = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=train_csv,
            baseline_cache=base_cache,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )
    assert cli_main is not None

    # Execute rank 1 first (capturing its local bundle), then rank 0 (merging rank 0 + rank 1 bundles)!
    captured_r1: dict[str, object] = {}
    active_rank = 1

    class _InProcessTwoRankDist:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def barrier() -> None:
            return None

        @staticmethod
        def all_gather_object(out_list: list[object], obj: object) -> None:
            if obj is None or isinstance(obj, str):
                out_list[0] = None
                out_list[1] = None
                return
            if active_rank == 1:
                captured_r1["bundle"] = obj
                out_list[0] = {"windows": [], "long_10s": [], "probe_10s": None}
                out_list[1] = obj
            else:
                out_list[0] = obj
                out_list[1] = captured_r1["bundle"]

    monkeypatch.setattr(psfr_eval_mod, "cleanup_distributed", lambda _d: None)
    monkeypatch.setattr(psfr_eval_mod, "dist", _InProcessTwoRankDist)

    out_2r = tmp_path / "sim_2r"
    monkeypatch.setattr(
        psfr_eval_mod,
        "setup_distributed",
        lambda _dev: (True, 1, 1, 2, torch.device("cpu")),
    )
    _ = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_2r,
            baseline_cache=base_cache,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )
    # Rank 1 must not write summary.json / metrics_10s.npz / probe_10s.npz!
    assert not (out_2r / "summary.json").exists()

    active_rank = 0
    monkeypatch.setattr(
        psfr_eval_mod,
        "setup_distributed",
        lambda _dev: (True, 0, 0, 2, torch.device("cpu")),
    )
    _ = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_2r,
            baseline_cache=base_cache,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )

    sum_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    assert sum_2r["model"]["psf"]["overall"]["hellinger"] == pytest.approx(
        sum_1r["model"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
    )
    assert sum_2r["long_exposure_10s"]["model"]["psf"]["overall"]["hellinger"] == pytest.approx(
        sum_1r["long_exposure_10s"]["model"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
    )
    assert sum_2r["long_exposure_10s"]["model"]["phase"]["phase_rms_rad"] == pytest.approx(
        sum_1r["long_exposure_10s"]["model"]["phase"]["phase_rms_rad"], rel=1e-6, abs=1e-7
    )
    for fn in ("IRCS_J", "IRCS_H", "IRCS_Kp"):
        assert sum_2r["long_exposure_10s"]["polychromatic_on_axis"]["by_filter"][fn]["hellinger"] == pytest.approx(
            sum_1r["long_exposure_10s"]["polychromatic_on_axis"]["by_filter"][fn]["hellinger"], rel=1e-6, abs=1e-7
        )
    for art_name in ("metrics.npz", "metrics_10s.npz", "probe_10s.npz"):
        with np.load(out_1r / art_name, allow_pickle=False) as z1, np.load(out_2r / art_name, allow_pickle=False) as z2:
            assert set(z1.files) == set(z2.files)
            for k in z1.files:
                if z1[k].dtype.kind in ("U", "S", "b", "i", "u"):
                    assert np.array_equal(z1[k], z2[k]), f"Mismatch in {art_name}:{k}"
                else:
                    np.testing.assert_allclose(z2[k], z1[k], rtol=1e-6, atol=1e-7, err_msg=f"{art_name}:{k}")


@pytest.mark.ddp
def test_psfr_eval_10s_two_rank_gloo_ddp_parity(tmp_path: Path) -> None:
    """Task 2.2: Real 2-rank gloo DDP parity (rtol=1e-6, atol=1e-7) for 0.2s + 10.0s run_id-stacked evaluation."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import torch.multiprocessing as mp
    from ultimate_project.evaluation import run_psfr_eval
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for 10s gloo DDP eval parity test")

    port = _require_loopback_tcp_port()

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    for idx, camp in enumerate(("reference_profile", "reference_profile", "intermediate_profile")):
        _write_synthetic_specula_obs_tree(
            tmp_path / f"ddp10_obs_{idx}",
            pupil_f64,
            run_id=f"ddp10_run_{idx}",
            campaign=camp,
            profile_ids=["good"] if camp == "reference_profile" else ["good", "moderate"],
            observation_index=idx,
            zenith_angle_deg=0.0 if camp == "reference_profile" else 15.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[10.0],
            interpolation_alpha=(0.5 if camp == "intermediate_profile" else None),
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=9700 + idx,
            include_long_exposures=True,
        )

    train_csv = tmp_path / "ddp10_train.csv"
    train_csv.write_text(
        "exposure_dir\n"
        f"{tmp_path / 'ddp10_obs_0' / 'dataset' / 'data-000000.tar'}#ddp10_run_0_000000\n"
        f"{tmp_path / 'ddp10_obs_0' / 'dataset' / 'data-000001.tar'}#ddp10_run_0_000001\n",
        encoding="utf-8",
    )
    val_csv = tmp_path / "ddp10_val.csv"
    val_csv.write_text(
        "exposure_dir\n"
        f"{tmp_path / 'ddp10_obs_1' / 'dataset' / 'data-000000.tar'}#ddp10_run_1_000000\n"
        f"{tmp_path / 'ddp10_obs_1' / 'dataset' / 'data-000001.tar'}#ddp10_run_1_000001\n"
        f"{tmp_path / 'ddp10_obs_2' / 'dataset' / 'data-000000.tar'}#ddp10_run_2_000000\n"
        f"{tmp_path / 'ddp10_obs_2' / 'dataset' / 'data-000001.tar'}#ddp10_run_2_000001\n",
        encoding="utf-8",
    )

    ckpt = tmp_path / "ddp10_veran.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="veran_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=91,
        )
    )

    out_1r = tmp_path / "ddp10_1r"
    tb_1r = tmp_path / "tb_ddp10_1r"
    sum_1r = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=train_csv,
            baseline_cache=tmp_path / "c1.npz",
            tb_logdir=tb_1r,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )

    out_2r = tmp_path / "ddp10_2r"
    tb_2r = tmp_path / "tb_ddp10_2r"
    ddp_args: dict[str, object] = dict(
        manifest=val_csv,
        checkpoint=ckpt,
        output_dir=out_2r,
        train_manifest=train_csv,
        baseline_cache=tmp_path / "c2.npz",
        require_long_exposures=True,
        query_chunk=8,
        frame_chunk=2,
        device="cpu",
    )
    mp.spawn(_ddp_psfr_eval_tb_worker, args=(2, port, ddp_args, tb_2r), nprocs=2, join=True)

    sum_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    assert sum_2r["long_exposure_10s"]["model"]["psf"]["overall"]["hellinger"] == pytest.approx(
        sum_1r["long_exposure_10s"]["model"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
    )
    for fn in ("IRCS_J", "IRCS_H", "IRCS_Kp"):
        assert sum_2r["long_exposure_10s"]["polychromatic_on_axis"]["by_filter"][fn]["hellinger"] == pytest.approx(
            sum_1r["long_exposure_10s"]["polychromatic_on_axis"]["by_filter"][fn]["hellinger"], rel=1e-6, abs=1e-7
        )
    for art_name in ("metrics.npz", "metrics_10s.npz", "probe_10s.npz"):
        with np.load(out_1r / art_name, allow_pickle=False) as z1, np.load(out_2r / art_name, allow_pickle=False) as z2:
            for k in z1.files:
                if z1[k].dtype.kind in ("U", "S", "b", "i", "u"):
                    assert np.array_equal(z1[k], z2[k])
                else:
                    np.testing.assert_allclose(z2[k], z1[k], rtol=1e-6, atol=1e-7)
    assert (tb_2r / "rank_0").is_dir() and not (tb_2r / "rank_1").exists()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from ultimate_project.training.psfr_telemetry import (
        EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG,
        EVAL_PROBE_10S_FIGURE_TAG,
        EVAL_WIDEFIELD_10S_FIGURE_TAG,
    )

    ea_ddp10 = EventAccumulator(str(tb_2r / "rank_0"), size_guidance={"images": 0, "scalars": 0})
    ea_ddp10.Reload()
    assert {
        EVAL_WIDEFIELD_10S_FIGURE_TAG,
        EVAL_PROBE_10S_FIGURE_TAG,
        EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG,
    } <= set(ea_ddp10.Tags().get("images", []))
    assert "eval_10s/polychromatic/ircs_j/hellinger" in set(ea_ddp10.Tags().get("scalars", []))


def test_render_polychromatic_ircs_eval_figure_and_10s_probe_figure_titles_and_leak_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 3.1: Variable-bin NaN-masked IRCS polychromatic figure, 10s suptitle overrides, unit labels, and leak safety."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    import numpy as np
    from ultimate_project.optics import SUBARU_DIAMETER_M
    from ultimate_project.training import (
        EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG,
        EVAL_PROBE_10S_FIGURE_TAG,
        EVAL_WIDEFIELD_10S_FIGURE_TAG,
        render_polychromatic_ircs_eval_figure,
        render_psfr_eval_figure,
        render_supervised_probe_figure,
    )

    assert EVAL_WIDEFIELD_10S_FIGURE_TAG == "eval/widefield_wing_and_mtf_10s"
    assert EVAL_PROBE_10S_FIGURE_TAG == "eval/probe_10s_phase_psf_mtf"
    assert EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG == "eval/polychromatic_ircs_10s"

    def _collect_fig_strings(fig: Figure) -> str:
        chunks: list[str] = []
        if fig._suptitle is not None:  # type: ignore[attr-defined]
            chunks.append(fig._suptitle.get_text())  # type: ignore[attr-defined]
        for ax in fig.axes:
            chunks.extend([ax.get_title(), ax.get_xlabel(), ax.get_ylabel()])
            chunks.extend(t.get_text() for t in ax.get_xticklabels())
            chunks.extend(t.get_text() for t in ax.get_yticklabels())
            leg = ax.get_legend()
            if leg is not None:
                chunks.extend(t.get_text() for t in leg.get_texts())
        return "\n".join(chunks)

    fignums_before = list(plt.get_fignums())

    # 1. Construct variable-bin NaN-padded 4-filter IRCS + custom payload (59/45/35/40 rad bins, 17/21/28/20 MTF bins)
    rad_counts = (59, 45, 35, 40)
    mtf_counts = (17, 21, 28, 20)
    rad_max = max(rad_counts)
    mtf_max = max(mtf_counts)
    n_f = 4

    rad_centers = np.full((n_f, rad_max), np.nan, dtype=np.float64)
    rad_dex = np.full((n_f, rad_max), np.nan, dtype=np.float64)
    mtf_centers = np.full((n_f, mtf_max), np.nan, dtype=np.float64)
    mtf_pred = np.full((n_f, mtf_max), np.nan, dtype=np.float64)
    mtf_true = np.full((n_f, mtf_max), np.nan, dtype=np.float64)
    mtf_err = np.full((n_f, mtf_max), np.nan, dtype=np.float64)

    max_r_vals = (57.3, 43.4, 33.3, 48.0)
    max_u_vals = (1.12, 1.46, 1.89, 1.30)
    for i, (rc, mc, r_hi, u_hi) in enumerate(zip(rad_counts, mtf_counts, max_r_vals, max_u_vals, strict=True)):
        rad_centers[i, :rc] = np.linspace(0.5, r_hi, rc)
        rad_dex[i, :rc] = 0.03 + 0.01 * i + 0.002 * np.linspace(0.0, 5.0, rc)
        mtf_centers[i, :mc] = np.linspace(0.04, u_hi, mc)
        mtf_true[i, :mc] = np.exp(-2.2 * np.linspace(0.04, u_hi, mc))
        mtf_pred[i, :mc] = 0.96 * mtf_true[i, :mc]
        mtf_err[i, :mc] = 0.04 + 0.01 * i

    poly_npz = {
        "polychromatic_filter_names": np.asarray(["IRCS_J", "IRCS_H", "IRCS_Kp", "NB_1644"]),
        "polychromatic_effective_wavelength_nm": np.asarray([1248.38, 1629.83, 2112.52, 1644.0], dtype=np.float64),
        "polychromatic_pixel_scale_mas": np.asarray([20.57, 20.57, 20.57, 52.77], dtype=np.float64),
        "polychromatic_radial_bin_centers_lam_d_by_filter": rad_centers,
        "polychromatic_radial_dex_by_filter": rad_dex,
        "polychromatic_mtf_bin_centers_u_norm_by_filter": mtf_centers,
        "polychromatic_mtf_pred_radial_by_filter": mtf_pred,
        "polychromatic_mtf_true_radial_by_filter": mtf_true,
        "polychromatic_mtf_rel_error_curve_by_filter": mtf_err,
    }
    poly_summary_10s = {
        "num_observations": 4,
        "total_frames_per_observation": 5000,
        "exposure_duration_s": 10.0,
        "optical_geometry": {
            "core_radius_lam_d": 2.44,
            "ao_nyquist_radius_lam_d": 16.0,
            "diameter_m": SUBARU_DIAMETER_M,
        },
        "polychromatic_on_axis": {
            "overall": {"hellinger": 0.0123, "mtf_rel_error": 0.045},
        },
    }

    fig_poly = render_polychromatic_ircs_eval_figure(poly_summary_10s, poly_npz)
    try:
        assert isinstance(fig_poly.canvas, FigureCanvasAgg)
        # Reconstructed IRCS_J/H/Kp bin counts enable GridSpec(2, 2) with N_px(r) & N_uv(u) strips
        assert len(fig_poly.axes) == 4
        ax_dex, ax_mtf, ax_npx, ax_nuv = fig_poly.axes[0], fig_poly.axes[1], fig_poly.axes[2], fig_poly.axes[3]
        # 4 unclipped filter radial curves + 2 vertical markers (2.44 core, 16.0 Nyquist) = 6 Line2D artists
        dex_lines = ax_dex.get_lines()
        assert len(dex_lines) == 6
        assert [len(ln.get_xdata()) for ln in dex_lines[:4]] == list(rad_counts)
        for ln in dex_lines[:4]:
            assert np.all(np.isfinite(ln.get_xdata())) and np.all(np.isfinite(ln.get_ydata()))
        # 4 filters x 3 nominal-passband-masked curves (GT, PSFR, |dMTF|/MTF) + 2 undersampled Nyquist lines
        # (IRCS_J 0.79, NB_1644 0.41) + 1 nominal u = D/lam_eff cutoff line = 15 Line2D artists
        assert ax_mtf.get_xlim() == pytest.approx((0.0, 1.03), abs=1e-5)
        mtf_lines = ax_mtf.get_lines()
        assert len(mtf_lines) == 15
        for f_i in range(4):
            for sub_j in range(3):
                ln = mtf_lines[3 * f_i + sub_j]
                xd = np.asarray(ln.get_xdata(), dtype=np.float64)
                yd = np.asarray(ln.get_ydata(), dtype=np.float64)
                assert xd.size > 0 and xd.size <= mtf_counts[f_i]
                assert np.all(np.isfinite(xd)) and np.all(np.isfinite(yd))
                assert float(np.max(xd)) <= 1.0 + 1e-6
        # Bottom count strips carry the 3 matched IRCS filters (NB_1644 has unmatched synthetic counts)
        assert len(ax_npx.get_lines()) == 5  # 3 IRCS step curves + 2 vertical markers (core, Nyquist)
        assert len(ax_nuv.get_lines()) == 6  # 3 IRCS flush step curves + 2 undersampled Nyquist + 1 cutoff
        for ln in ax_nuv.get_lines():
            if len(ln.get_xdata()) > 2:
                assert float(np.max(ln.get_xdata())) <= 1.0 + 1e-6

        poly_text = _collect_fig_strings(fig_poly)
        for tok in (
            "10.0 s",
            "N=4 observations",
            "5000 frames/obs",
            "IRCS_J",
            "IRCS_H",
            "IRCS_Kp",
            "NB_1644",
            "20.57 mas/px",
            "52.77 mas/px",
            "lam/D",
            "2.44",
            "16.0",
            "dex",
            "u / (D / lam_eff)",
            "u = D/lam_eff cutoff",
            "IRCS_J 1D Nyquist",
            "NB_1644 1D Nyquist",
            "7.92223",
            "|dMTF|/MTF",
            "N_px(r)",
            "N_uv(u)",
        ):
            assert tok in poly_text, f"Missing expected token {tok!r} in IRCS polychromatic figure"
        assert "SPECULA" not in poly_text
    finally:
        plt.close(fig_poly)
    assert list(plt.get_fignums()) == fignums_before

    fig_poly_ov = render_polychromatic_ircs_eval_figure(
        poly_summary_10s, poly_npz, suptitle_override="Custom IRCS 10s Header"
    )
    try:
        assert "Custom IRCS 10s Header" in _collect_fig_strings(fig_poly_ov)
    finally:
        plt.close(fig_poly_ov)
    assert list(plt.get_fignums()) == fignums_before

    # 2. Verify 0.2s default vs 10.0s override on render_psfr_eval_figure and render_supervised_probe_figure
    wf_npz = {
        "radial_bin_centers_lam_d": np.linspace(0.5, 45.0, 47, dtype=np.float64),
        "mtf_bin_centers_u_norm": np.linspace(0.05, 1.0, 16, dtype=np.float64),
        "bands_nm": np.asarray([1250.0, 2200.0], dtype=np.float64),
        "model_radial_dex_by_band_zone": np.full((2, 5, 47), 0.04, dtype=np.float64),
        "model_mtf_true_radial_by_band_zone": np.full((2, 5, 16), 0.5, dtype=np.float64),
        "model_mtf_pred_radial_by_band_zone": np.full((2, 5, 16), 0.48, dtype=np.float64),
        "model_mtf_rel_error_curve_by_band_zone": np.full((2, 5, 16), 0.04, dtype=np.float64),
    }
    wf_summary = {
        "num_exposures": 50,
        "num_observations": 2,
        "total_frames_per_observation": 5000,
        "exposure_duration_s": 10.0,
        "model": {"psf": {"overall": {"hellinger": 0.025}}, "phase": {"phase_rms_rad": 0.312}},
    }
    fig_wf_02 = render_psfr_eval_figure(wf_summary, wf_npz)
    try:
        t02 = _collect_fig_strings(fig_wf_02)
        assert "Wide-Field Eval (N=50 exposures)" in t02
    finally:
        plt.close(fig_wf_02)

    fig_wf_10 = render_psfr_eval_figure(wf_summary, wf_npz, long_exposure_10s=True)
    try:
        t10 = _collect_fig_strings(fig_wf_10)
        for tok in ("Long-Exposure Wide-Field Eval", "10.0 s", "N=2 observations", "5000 frames/obs", "Hellinger=0.0250", "Phase RMS=0.312 rad"):
            assert tok in t10
    finally:
        plt.close(fig_wf_10)

    probe_10s = {
        "run_id": np.asarray("obs_ref_007"),
        "num_windows": np.int64(50),
        "n_frames": np.int64(5000),
        "exposure_duration_s": np.float64(10.0),
        "global_step": np.int64(4200),
        "epoch": np.int64(0),
        "lr": np.float32(0.0),
        "schedule_phase": np.asarray("eval_10s"),
        "bands_nm": np.asarray([1250.0, 2200.0], dtype=np.float32),
        "panel_field_xy_arcsec": np.asarray([[0.0, 0.0], [10.5, -10.5]], dtype=np.float32),
        "phase_rms_rad": np.float32(0.285),
        "veran_phase_rms_rad": np.float32(0.291),
        "hellinger_j": np.float32(0.0195),
        "hellinger_k": np.float32(0.0142),
        "mtf_rel_error_passband_j": np.float32(0.031),
        "radial_bin_centers_lam_d": np.linspace(0.5, 45.0, 47, dtype=np.float32),
        "radial_dex_j": np.full(47, 0.03, dtype=np.float32),
        "radial_dex_k": np.full(47, 0.02, dtype=np.float32),
        "mtf_bin_centers_u_norm": np.linspace(0.05, 1.0, 16, dtype=np.float32),
        "mtf_true_on_axis_j": np.linspace(0.95, 0.05, 16, dtype=np.float32),
        "mtf_pred_on_axis_j": np.linspace(0.93, 0.05, 16, dtype=np.float32),
        "mtf_rel_error_j": np.full(16, 0.03, dtype=np.float32),
        "phase_true_mid_j_rad": np.zeros((32, 32), dtype=np.float16),
        "phase_pred_mid_j_rad": np.full((32, 32), 0.1, dtype=np.float16),
        "psf_true_panel": np.full((2, 2, 16, 16), 1e-3, dtype=np.float32),
        "psf_pred_panel": np.full((2, 2, 16, 16), 1e-3, dtype=np.float32),
    }
    fig_pr_default = render_supervised_probe_figure(probe_10s)
    try:
        assert "PSF-Reconstruction Transformer WSD Probe | step 4200" in _collect_fig_strings(fig_pr_default)
    finally:
        plt.close(fig_pr_default)

    fig_pr_10s = render_supervised_probe_figure(probe_10s, long_exposure_10s=True)
    try:
        tp10 = _collect_fig_strings(fig_pr_10s)
        for tok in (
            "Long-Exposure Eval Probe (10.0 s, 5000 frames/50 windows)",
            "run_id=obs_ref_007 (step 4200)",
            "Hellinger J/K=0.0195/0.0142",
            "Phase RMS=0.285 rad",
            "R_coh RMS=0.291 rad",
        ):
            assert tok in tp10
    finally:
        plt.close(fig_pr_10s)
    assert list(plt.get_fignums()) == fignums_before

    # 3. Error & dpi < 36 validation + zero figure handle leaks
    with pytest.raises(ValueError, match="dpi"):
        render_polychromatic_ircs_eval_figure(poly_summary_10s, poly_npz, dpi=24)
    bad_poly = dict(poly_npz)
    bad_poly["polychromatic_radial_dex_by_filter"] = np.zeros((2, 10), dtype=np.float64)
    with pytest.raises(ValueError):
        render_polychromatic_ircs_eval_figure(poly_summary_10s, bad_poly)

    def _fail_suptitle(_self: object, *_a: object, **_k: object) -> None:
        raise RuntimeError("simulated suptitle failure")

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(Figure, "suptitle", _fail_suptitle)
        with pytest.raises(RuntimeError, match="simulated suptitle failure"):
            render_polychromatic_ircs_eval_figure(poly_summary_10s, poly_npz)
        with pytest.raises(RuntimeError, match="simulated suptitle failure"):
            render_psfr_eval_figure(wf_summary, wf_npz, long_exposure_10s=True)
    assert list(plt.get_fignums()) == fignums_before


def test_psfr_eval_10s_tensorboard_rank0_scalars_and_figures_across_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 3.1: Rank-0 eval_10s/* scalars & 10s diagnostic figures across pixel_softmax vs veran_otf/unified_otf."""
    from types import SimpleNamespace
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import ultimate_project.evaluation.psfr_eval as psfr_eval_mod
    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.training import (
        EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG,
        EVAL_PROBE_10S_FIGURE_TAG,
        EVAL_TURBULENCE_10S_FIGURE_TAG,
        EVAL_WIDEFIELD_10S_FIGURE_TAG,
        EVAL_WIDEFIELD_FIGURE_TAG,
        log_psfr_eval_to_tensorboard,
        run_psfr_train,
    )

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for 10s TensorBoard eval test")

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    obs_root = tmp_path / "obs_tb10"
    for idx, camp in enumerate(("reference_profile", "reference_profile", "intermediate_profile")):
        _write_synthetic_specula_obs_tree(
            obs_root / ("reference" if camp == "reference_profile" else "intermediate") / f"obs_{idx:06d}",
            pupil_f64,
            run_id=f"tb10_run_{idx}",
            campaign=camp,
            profile_ids=["good"] if camp == "reference_profile" else ["good", "moderate"],
            observation_index=idx,
            zenith_angle_deg=0.0 if camp == "reference_profile" else 15.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[9.5, 14.0],
            interpolation_alpha=(0.4 if camp == "intermediate_profile" else None),
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=9800 + idx,
            include_long_exposures=True,
        )
    idx_dir = tmp_path / "idx_tb10"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    # Build disjoint 1-obs train manifest (tb10_run_0) and 2-obs val manifest (tb10_run_1, tb10_run_2)
    import csv

    rows_all: list[dict[str, str]] = []
    cols: list[str] = []
    for sp in ("train.csv", "val.csv", "test.csv"):
        p_sp = idx_dir / sp
        if p_sp.is_file():
            with p_sp.open(newline="", encoding="utf-8") as fh:
                rd = csv.DictReader(fh)
                if not cols and rd.fieldnames:
                    cols = list(rd.fieldnames)
                rows_all.extend(list(rd))
    train_csv = idx_dir / "tb10_train.csv"
    val_csv = idx_dir / "tb10_val.csv"
    for p_out, rids in ((train_csv, {"tb10_run_0"}), (val_csv, {"tb10_run_1", "tb10_run_2"})):
        with p_out.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols)
            wr.writeheader()
            wr.writerows([r for r in rows_all if r["run_id"] in rids])

    figs_before = set(plt.get_fignums())
    base_cache = tmp_path / "tb10_base.npz"
    eval_dev = str(_best_test_device())

    for head in ("pixel_softmax", "veran_otf", "unified_otf"):
        ckpt = tmp_path / f"tb10_{head}.pt"
        run_psfr_train(
            SimpleNamespace(
                manifest=train_csv,
                val_manifest=None,
                checkpoint=ckpt,
                no_probes=True,
                psf_head=head,
                coherent_fourier_max_cycles=16,
                uncert_polar_rings=5,
                dim=16,
                decoder_dim=16,
                heads=2,
                encoder_pairs=1,
                phase_depth=1,
                psf_depth=1,
                frame_chunk=2,
                grad_accum=1,
                max_steps=2,
                device=eval_dev,
                seed=95,
            )
        )
        out_dir = tmp_path / f"out_tb10_{head}"
        tb_dir = tmp_path / f"tb_tb10_{head}"
        summary = run_psfr_eval(
            SimpleNamespace(
                manifest=val_csv,
                checkpoint=ckpt,
                output_dir=out_dir,
                train_manifest=train_csv,
                baseline_cache=base_cache,
                tb_logdir=tb_dir,
                require_long_exposures=True,
                query_chunk=8,
                frame_chunk=2,
                device=eval_dev,
            )
        )
        assert set(plt.get_fignums()) == figs_before

        ea = EventAccumulator(str(tb_dir), size_guidance={"images": 0, "scalars": 0})
        ea.Reload()
        tags = ea.Tags()
        assert tags["histograms"] == []
        s_tags = set(tags.get("scalars", []))
        i_tags = set(tags.get("images", []))

        # 0.2s and 10.0s wide-field scalars present at global_step == 2
        for req_s in (
            "eval/phase/phase_rms_rad",
            "eval/psf/overall/hellinger",
            "eval/baseline/psf/overall/hellinger",
            "eval_10s/window_vs_long_psf_max_l1",
            "eval_10s/phase/phase_rms_rad",
            "eval_10s/phase/abs_piston_rad",
            "eval_10s/phase/signed_piston_rad",
            "eval_10s/psf/overall/hellinger",
            "eval_10s/psf/j/radial_dex_super_nyquist_wings",
            "eval_10s/psf/k/mtf_rel_error",
            "eval_10s/outer_field/j/hellinger_super_nyquist_wings",
            "eval_10s/baseline/psf/overall/hellinger",
        ):
            assert req_s in s_tags, f"Missing {req_s} on {head}"
            evs = ea.Scalars(req_s)
            assert len(evs) == 1 and evs[0].step == 2 and math.isfinite(float(evs[0].value))

        assert EVAL_WIDEFIELD_FIGURE_TAG in i_tags
        assert EVAL_WIDEFIELD_10S_FIGURE_TAG in i_tags
        assert EVAL_PROBE_10S_FIGURE_TAG in i_tags
        assert EVAL_TURBULENCE_10S_FIGURE_TAG in i_tags

        # Standalone rank-0 PNG and Type-42 PDF 10s figures exported into --output-dir
        for fig_stem in ("widefield_wing_and_mtf_10s", "turbulence_10s", "probe_10s_phase_psf_mtf"):
            assert (out_dir / f"{fig_stem}.png").is_file()
            assert (out_dir / f"{fig_stem}.pdf").is_file()

        if head == "pixel_softmax":
            assert EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG not in i_tags
            assert not (out_dir / "polychromatic_ircs_10s.png").exists()
            assert not (out_dir / "polychromatic_ircs_10s.pdf").exists()
            assert not any(t.startswith("eval_10s/polychromatic/") for t in s_tags)
            assert "eval_10s/phase/veran_phase_rms_rad" not in s_tags
            assert "veran_phase_rms_rad" not in summary["long_exposure_10s"]["model"]["phase"]
            with np.load(out_dir / "metrics_10s.npz", allow_pickle=False) as m10_pix:
                assert "veran_phase_rms_rad" not in m10_pix.files
        else:
            assert EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG in i_tags
            assert (out_dir / "polychromatic_ircs_10s.png").is_file()
            assert (out_dir / "polychromatic_ircs_10s.pdf").is_file()
            assert "eval_10s/phase/veran_phase_rms_rad" in s_tags
            long_phase_sec = summary["long_exposure_10s"]["model"]["phase"]
            assert "veran_phase_rms_rad" in long_phase_sec
            assert "veran_phase_rms_rad_mean" in summary["long_exposure_10s"]["model"]["by_run_id"]["dispersion"]
            for camp_sec in summary["long_exposure_10s"]["by_campaign"].values():
                assert "veran_phase_rms_rad" in camp_sec["phase"]
            if head == "unified_otf":
                assert ea.Scalars("eval_10s/phase/veran_phase_rms_rad")[0].value == pytest.approx(
                    ea.Scalars("eval_10s/phase/phase_rms_rad")[0].value, abs=1e-6
                )
            for p_pref in ("overall", "ircs_j", "ircs_h", "ircs_kp"):
                for p_k in (
                    "hellinger",
                    "hellinger_super_nyquist_wings",
                    "radial_dex_core",
                    "radial_dex_ao_control",
                    "radial_dex_super_nyquist_wings",
                    "mtf_rel_error",
                    "flux_abs_error",
                    "centroid_error_mas",
                    "strehl",
                    "fwhm_mas",
                    "ee50_mas",
                ):
                    t_full = f"eval_10s/polychromatic/{p_pref}/{p_k}"
                    assert t_full in s_tags, f"Missing {t_full} on {head}"
                    assert math.isfinite(float(ea.Scalars(t_full)[0].value))
            for img_t in (
                EVAL_WIDEFIELD_FIGURE_TAG,
                EVAL_WIDEFIELD_10S_FIGURE_TAG,
                EVAL_PROBE_10S_FIGURE_TAG,
                EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG,
                EVAL_TURBULENCE_10S_FIGURE_TAG,
            ):
                imgs = ea.Images(img_t)
                assert len(imgs) == 1 and imgs[0].step == 2 and len(imgs[0].encoded_image_string) > 100

            # Verify add_figure exception leak safety across all 5 figure emissions!
            with (
                np.load(out_dir / "metrics.npz", allow_pickle=False) as m02,
                np.load(out_dir / "metrics_10s.npz", allow_pickle=False) as m10,
                np.load(out_dir / "probe_10s.npz", allow_pickle=False) as p10,
            ):
                m02_d = {k: m02[k] for k in m02.files}
                m10_d = {k: m10[k] for k in m10.files}
                p10_d = {k: p10[k] for k in p10.files}
            assert m10_d["veran_phase_rms_rad"].shape == (2,)
            assert ea.Scalars("eval_10s/phase/veran_phase_rms_rad")[0].value == pytest.approx(
                float(np.mean(m10_d["veran_phase_rms_rad"])), abs=1e-6
            )
            for fail_on_call in (1, 2, 3, 4, 5):
                seen_figs = 0

                class _FailNthFigWriter:
                    def add_scalar(self, *_a: object, **_kw: object) -> None:
                        return None

                    def add_figure(self, *_a: object, **_kw: object) -> None:
                        nonlocal seen_figs
                        seen_figs += 1
                        if seen_figs == fail_on_call:
                            raise RuntimeError(f"fail figure {fail_on_call}")

                with pytest.raises(RuntimeError, match=f"fail figure {fail_on_call}"):
                    log_psfr_eval_to_tensorboard(
                        _FailNthFigWriter(),
                        summary,
                        m02_d,
                        npz_payload_10s=m10_d,
                        probe_10s_payload=p10_d,
                        step_idx=2,
                    )
                assert set(plt.get_fignums()) == figs_before

    # Simulated non-zero DDP rank (rank=1, world_size=2) must write zero event files!
    tb_rank1 = tmp_path / "tb_nonzero_rank1"

    class _FakeRank1Dist:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def barrier() -> None:
            return None

        @staticmethod
        def all_gather_object(out_list: list[object], obj: object) -> None:
            out_list[0] = obj
            out_list[1] = obj

    monkeypatch.setattr(psfr_eval_mod, "setup_distributed", lambda _d: (True, 1, 1, 2, torch.device("cpu")))
    monkeypatch.setattr(psfr_eval_mod, "cleanup_distributed", lambda _d: None)
    monkeypatch.setattr(psfr_eval_mod, "dist", _FakeRank1Dist)
    _ = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=tmp_path / "tb10_veran_otf.pt",
            output_dir=tmp_path / "out_rank1_noop",
            baseline_cache=base_cache,
            tb_logdir=tb_rank1,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )
    assert not tb_rank1.exists()
    out_rank1_dir = tmp_path / "out_rank1_noop"
    assert not out_rank1_dir.exists() or list(out_rank1_dir.glob("*.png")) == []
    assert not out_rank1_dir.exists() or list(out_rank1_dir.glob("*.pdf")) == []


def test_stamp_grid_geometry_bin_counts_partition_of_unity_and_ircs_grids() -> None:
    """StampGridGeometry radial/MTF bin counts partition stamp^2 and stamp^2 - 1 identically across native and IRCS grids."""
    import numpy as np
    from ultimate_project.evaluation.psfr_eval import (
        analytical_pixel_scale_mas,
        build_stamp_grid_geometry,
    )
    from ultimate_project.optics import (
        IRCS_20MAS_PIXEL_SCALE_MAS,
        SUBARU_DIAMETER_M,
        ircs_h_filter,
        ircs_j_filter,
        ircs_kp_filter,
    )

    # 1. Native 128x128 0.5 lam/D grid exact counts.
    geom_128 = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    assert geom_128.radial_bin_counts.dtype == np.int64
    assert geom_128.mtf_bin_counts.dtype == np.int64
    assert geom_128.radial_bin_counts.shape == (47,)
    assert int(geom_128.radial_bin_counts.sum()) == 128 * 128 == 16384
    assert int(geom_128.radial_bin_counts[0]) == 13
    assert int(geom_128.radial_bin_counts[32]) == 790
    assert int(geom_128.radial_bin_counts[46]) == 1
    assert int(geom_128.mtf_bin_counts.sum()) == 128 * 128 - 1 == 16383
    np.testing.assert_allclose(
        1.0 / geom_128.radial_proj.max(axis=0),
        geom_128.radial_bin_counts,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        1.0 / geom_128.mtf_proj.max(axis=0),
        geom_128.mtf_bin_counts,
        rtol=0.0,
        atol=1e-12,
    )

    # 2. All three 20.57 mas/px IRCS filter grids (IRCS_J, IRCS_H, IRCS_Kp).
    expected_nom_edges = np.column_stack([np.linspace(0.0, 1.0, 17)[:-1], np.linspace(0.0, 1.0, 17)[1:]])
    for filt in (ircs_j_filter(), ircs_h_filter(), ircs_kp_filter()):
        u_cut_f = float(filt.effective_wavelength_nm) / float(filt.wavelengths_nm[0].item())
        ref_px = analytical_pixel_scale_mas(
            filt.effective_wavelength_nm,
            pupil_diameter_px=256,
            fft_size=512,
            diameter_m=SUBARU_DIAMETER_M,
        )
        g_f = build_stamp_grid_geometry(
            128,
            pupil_diameter_px=256,
            fft_size=512,
            patch_grid=32,
            scale_lam_d_per_px=(IRCS_20MAS_PIXEL_SCALE_MAS / ref_px) * (256.0 / 512.0),
            mtf_cutoff_u_norm=u_cut_f,
        )
        assert g_f.radial_bin_counts.dtype == np.int64
        assert g_f.mtf_bin_counts.dtype == np.int64
        assert int(g_f.radial_bin_counts.sum()) == 16384
        assert int(g_f.mtf_bin_counts.sum()) == 16383
        assert (g_f.radial_bin_counts > 0).all()
        assert (g_f.mtf_bin_counts > 0).all()
        # Option 3: exact 16 non-straddling nominal (0.0, 1.0] passband annuli across all filters,
        # non-straddling blue-halfband annuli on (1.0, u_cut_f], and beyond_cutoff_mask on u > u_cut_f.
        assert int(g_f.mtf_passband_mask.sum()) == 16
        np.testing.assert_allclose(
            g_f.mtf_edges_u_norm[g_f.mtf_passband_mask],
            expected_nom_edges,
            rtol=0.0,
            atol=1e-12,
        )
        u_flat_f = g_f.u_norm.reshape(-1)
        beyond_flat_f = g_f.beyond_cutoff_mask.reshape(-1)
        assert np.array_equal(beyond_flat_f, u_flat_f > u_cut_f + 1e-12)
        for b_idx, is_pb in enumerate(g_f.mtf_passband_mask.tolist()):
            in_b = g_f.mtf_proj[:, b_idx] > 0.0
            assert in_b.any()
            if is_pb:
                assert float(np.max(u_flat_f[in_b])) <= 1.0 + 1e-12
            elif float(g_f.mtf_edges_u_norm[b_idx, 1]) <= u_cut_f + 1e-9:
                assert float(np.min(u_flat_f[in_b])) > 1.0 + 1e-12
                assert float(np.max(u_flat_f[in_b])) <= u_cut_f + 1e-12
                assert not bool(beyond_flat_f[in_b].any())
            else:
                assert float(np.min(u_flat_f[in_b])) > u_cut_f + 1e-12
                assert bool(beyond_flat_f[in_b].all())
        np.testing.assert_allclose(1.0 / g_f.radial_proj.max(axis=0), g_f.radial_bin_counts, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(1.0 / g_f.mtf_proj.max(axis=0), g_f.mtf_bin_counts, rtol=0.0, atol=1e-12)

    # 3. General even and odd stamp sizes.
    for stamp_side in (8, 16, 31, 64, 128):
        g_s = build_stamp_grid_geometry(stamp_side, pupil_diameter_px=256, fft_size=512, patch_grid=32)
        assert g_s.radial_bin_counts.dtype == np.int64
        assert g_s.mtf_bin_counts.dtype == np.int64
        assert int(g_s.radial_bin_counts.sum()) == stamp_side * stamp_side
        assert int(g_s.mtf_bin_counts.sum()) == stamp_side * stamp_side - 1
        np.testing.assert_allclose(1.0 / g_s.radial_proj.max(axis=0), g_s.radial_bin_counts, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(1.0 / g_s.mtf_proj.max(axis=0), g_s.mtf_bin_counts, rtol=0.0, atol=1e-12)


def test_psfr_eval_polychromatic_baseline_cache_upgrade_graceful_omit_and_10s_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 1.2: Incremental v2 cache upgrade (zero psf_j/k rescan), legacy omit, custom filters, and 0.2s/10s exports."""
    import numpy as np
    from types import SimpleNamespace
    import ultimate_project.data.specula as specula_mod
    import ultimate_project.evaluation.psfr_eval as psfr_eval_mod
    from ultimate_project.cli import main as cli_main
    from ultimate_project.data.specula import (
        coerce_exposure_ref,
        exposure_field_catalog,
        exposure_residual_phase,
        read_supervised_exposures,
        streaming_mean_psf_baseline,
    )
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.optics import (
        IRCS_20MAS_PIXEL_SCALE_MAS,
        integrated_polychromatic_on_axis_psf,
        ircs_h_filter,
        ircs_j_filter,
        ircs_kp_filter,
    )
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for polychromatic baseline cache upgrade test")

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    obs_root = tmp_path / "obs_poly_base"
    for k in range(3):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"polybase_run_{k}",
            campaign="reference_profile",
            profile_ids=["good", "moderate", "bad"][k : k + 1],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[8.0 + 3.0 * k],
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=7100 + k,
            include_long_exposures=True,
        )
    idx_dir = tmp_path / "idx_poly_base"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    train_csv = idx_dir / "train.csv"
    val_csv = idx_dir / "val.csv"
    train_records = read_supervised_exposures(train_csv)
    assert len(train_records) >= 2

    eval_dev = str(_best_test_device())
    ckpt = tmp_path / "unified_poly_base.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device=eval_dev,
            seed=41,
        )
    )

    custom_csv = tmp_path / "custom_nb.csv"
    custom_csv.write_text("wavelength_nm,throughput\n1580.0,0.4\n1640.0,1.0\n1700.0,0.4\n", encoding="utf-8")

    # Build a legacy v2 monochromatic-only baseline cache (NO mean_polychromatic_on_axis_stamps).
    expected_wf_base = streaming_mean_psf_baseline(train_records, field_chunk=4)
    ref_ids, ref_xy = exposure_field_catalog(train_records[0])
    legacy_cache = tmp_path / "legacy_v2_cache.npz"
    np.savez_compressed(
        legacy_cache,
        mean_psf_stamps=expected_wf_base.astype(np.float64),
        field_ids=np.asarray(ref_ids, dtype=np.int64),
        field_xy=np.asarray(ref_xy, dtype=np.float32),
        pupil=pupil_f64.astype(np.float32),
        num_exposures=np.asarray(len(train_records), dtype=np.int64),
        flux_normalization_version=np.asarray(2, dtype=np.int64),
    )

    # 1. Legacy monochromatic-only cache WITHOUT --train-manifest: succeeds and gracefully omits poly baseline.
    out_legacy = tmp_path / "eval_legacy_no_train"
    sum_legacy = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_legacy,
            train_manifest=None,
            baseline_cache=legacy_cache,
            filter_curve=[custom_csv],
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )
    assert "baseline" in sum_legacy
    assert "polychromatic_on_axis" not in sum_legacy["baseline"]
    assert "polychromatic_on_axis" not in sum_legacy["long_exposure_10s"]["baseline"]

    # Check Task 1.2 NPZ geometry counts & polychromatic GT/error/cutoff exports on both 0.2s and 10s.
    for npz_name in ("metrics.npz", "metrics_10s.npz"):
        with np.load(out_legacy / npz_name, allow_pickle=False) as mz:
            assert "baseline_polychromatic_filter_names" not in mz.files
            assert mz["radial_bin_counts"].dtype == np.int64
            assert int(mz["radial_bin_counts"].sum()) == 128 * 128
            assert mz["mtf_bin_counts"].dtype == np.int64
            assert int(mz["mtf_bin_counts"].sum()) == 128 * 128 - 1
            for req_key in (
                "polychromatic_strehl_true",
                "polychromatic_strehl_abs_error",
                "polychromatic_fwhm_true_mas",
                "polychromatic_fwhm_abs_error_mas",
                "polychromatic_ee50_true_mas",
                "polychromatic_ee50_abs_error_mas",
                "polychromatic_radial_bin_counts_by_filter",
                "polychromatic_mtf_bin_counts_by_filter",
                "polychromatic_mtf_passband_mask_by_filter",
                "polychromatic_mtf_cutoff_u_norm",
            ):
                assert req_key in mz.files, f"{npz_name} missing {req_key}"
            rad_cnts = mz["polychromatic_radial_bin_counts_by_filter"]
            mtf_cnts = mz["polychromatic_mtf_bin_counts_by_filter"]
            pb_masks = mz["polychromatic_mtf_passband_mask_by_filter"]
            cutoffs = mz["polychromatic_mtf_cutoff_u_norm"]
            assert pb_masks.dtype == bool
            assert cutoffs.shape == (4,)
            for f_i, filt in enumerate((ircs_j_filter(), ircs_h_filter(), ircs_kp_filter())):
                assert math.isclose(
                    float(cutoffs[f_i]),
                    float(filt.effective_wavelength_nm) / float(filt.wavelengths_nm[0].item()),
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                )
            for f_i in range(4):
                assert math.isclose(float(np.nansum(rad_cnts[f_i])), 16384.0, abs_tol=1e-9)
                assert math.isclose(float(np.nansum(mtf_cnts[f_i])), 16383.0, abs_tol=1e-9)
                valid_m = np.isfinite(mz["polychromatic_mtf_bin_centers_u_norm_by_filter"][f_i])
                assert not bool(pb_masks[f_i, ~valid_m].any())
                assert bool(pb_masks[f_i, valid_m].any())

    # 2. Incremental v2 cache upgrade WITH --train-manifest: ZERO rescan of psf_j/k.npy on train records!
    train_tar_paths = {str(coerce_exposure_ref(r).tar_path or coerce_exposure_ref(r).directory) for r in train_records}
    orig_exp_psf_stamps = specula_mod.exposure_psf_stamps

    def _forbid_train_psf_rescan(directory, *a, **kw):  # type: ignore[no-untyped-def]
        ref_check = coerce_exposure_ref(directory)
        loc = str(ref_check.tar_path or ref_check.directory)
        if loc in train_tar_paths:
            raise AssertionError(f"Incremental v2 upgrade must NOT rescan train psf_j/k.npy: {loc}")
        return orig_exp_psf_stamps(directory, *a, **kw)

    def _forbid_wf_shard(*_a, **_kw):  # type: ignore[no-untyped-def]
        raise AssertionError("Incremental v2 upgrade must NOT call accumulate_mean_psf_baseline_shard")

    monkeypatch.setattr(psfr_eval_mod, "accumulate_mean_psf_baseline_shard", _forbid_wf_shard)
    monkeypatch.setattr(psfr_eval_mod, "exposure_psf_stamps", _forbid_train_psf_rescan)
    monkeypatch.setattr(specula_mod, "exposure_psf_stamps", _forbid_train_psf_rescan)

    out_upgraded = tmp_path / "eval_upgraded"
    sum_upgraded = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_upgraded,
            train_manifest=train_csv,
            baseline_cache=legacy_cache,
            filter_curve=[custom_csv],
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )
    monkeypatch.setattr(psfr_eval_mod, "exposure_psf_stamps", orig_exp_psf_stamps)
    monkeypatch.setattr(specula_mod, "exposure_psf_stamps", orig_exp_psf_stamps)

    # Upgraded cache preserves wide-field mean_psf_stamps verbatim and populates [3, 128, 128] IRCS Mean-PSF!
    with np.load(legacy_cache, allow_pickle=False) as c_up:
        np.testing.assert_array_equal(c_up["mean_psf_stamps"], expected_wf_base)
        assert list(c_up["mean_polychromatic_filter_names"].tolist()) == ["IRCS_J", "IRCS_H", "IRCS_Kp"]
        assert c_up["mean_polychromatic_on_axis_stamps"].shape == (3, 128, 128)
        assert c_up["mean_polychromatic_on_axis_stamps"].dtype == np.float64
        np.testing.assert_allclose(
            c_up["mean_polychromatic_pixel_scale_mas"],
            np.full((3,), IRCS_20MAS_PIXEL_SCALE_MAS, dtype=np.float64),
            rtol=1e-6,
            atol=1e-6,
        )
        cached_poly_stamps = c_up["mean_polychromatic_on_axis_stamps"].copy()

    # Verify cached stamps match exact frame-weighted window-by-window integrated_polychromatic_on_axis_psf average.
    pupil_t = torch.from_numpy(pupil_f64.astype(np.float32))
    opt_cfg = SimpleNamespace(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=2)
    with torch.inference_mode():
        for f_i, filt in enumerate((ircs_j_filter(), ircs_h_filter(), ircs_kp_filter())):
            ref_sum = torch.zeros((128, 128), dtype=torch.float64)
            tot_f = 0
            for rec in train_records:
                ph = torch.from_numpy(exposure_residual_phase(rec, dtype=np.float32))
                t_w = int(ph.shape[0])
                psf_w = integrated_polychromatic_on_axis_psf(
                    ph.unsqueeze(0), pupil_t, filt, opt_cfg, use_chebyshev=True
                )[0].double()
                ref_sum = ref_sum + float(t_w) * psf_w
                tot_f += t_w
            ref_mean_np = (ref_sum / float(tot_f)).numpy()
            assert float(np.max(np.abs(cached_poly_stamps[f_i] - ref_mean_np))) <= 1e-5
            p_n = cached_poly_stamps[f_i] / cached_poly_stamps[f_i].sum()
            q_n = ref_mean_np / ref_mean_np.sum()
            hell = float(np.sqrt(0.5 * np.sum((np.sqrt(p_n) - np.sqrt(q_n)) ** 2)))
            assert hell < 1e-6

    # Both 0.2s and 10.0s summaries + NPZ arrays contain baseline["polychromatic_on_axis"] for all 4 filters!
    for sec in (sum_upgraded["baseline"], sum_upgraded["long_exposure_10s"]["baseline"]):
        bp = sec["polychromatic_on_axis"]
        assert bp["filters"] == ["IRCS_J", "IRCS_H", "IRCS_Kp", "custom_nb"]
        for fname in bp["filters"]:
            assert math.isfinite(float(bp["by_filter"][fname]["hellinger"]))
            assert math.isfinite(float(bp["by_filter"][fname]["strehl_abs_error"]))
    for npz_name in ("metrics.npz", "metrics_10s.npz"):
        with np.load(out_upgraded / npz_name, allow_pickle=False) as mz:
            assert list(mz["baseline_polychromatic_filter_names"].tolist()) == [
                "IRCS_J",
                "IRCS_H",
                "IRCS_Kp",
                "custom_nb",
            ]
            assert mz["baseline_polychromatic_hellinger"].shape[1] == 4
            assert mz["baseline_polychromatic_strehl_abs_error"].shape[1] == 4
            assert mz["baseline_polychromatic_radial_dex_by_filter"].shape[0] == 4

    # 3. Reuse upgraded cache WITHOUT --train-manifest + custom --filter-curve: zero train rescan, skips custom baseline cleanly!
    def _forbid_poly_shard(*_a, **_kw):  # type: ignore[no-untyped-def]
        raise AssertionError("Upgraded cache reuse must NOT call accumulate_mean_polychromatic_baseline_shard")

    monkeypatch.setattr(psfr_eval_mod, "accumulate_mean_polychromatic_baseline_shard", _forbid_poly_shard)
    out_reuse = tmp_path / "eval_reused_upgraded"
    sum_reuse = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_reuse,
            train_manifest=None,
            baseline_cache=legacy_cache,
            filter_curve=[custom_csv],
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )
    assert sum_reuse["polychromatic_on_axis"]["filters"] == ["IRCS_J", "IRCS_H", "IRCS_Kp", "custom_nb"]
    assert sum_reuse["baseline"]["polychromatic_on_axis"]["filters"] == ["IRCS_J", "IRCS_H", "IRCS_Kp"]
    assert sum_reuse["long_exposure_10s"]["baseline"]["polychromatic_on_axis"]["filters"] == [
        "IRCS_J",
        "IRCS_H",
        "IRCS_Kp",
    ]
    for fname in ("IRCS_J", "IRCS_H", "IRCS_Kp"):
        assert sum_reuse["baseline"]["polychromatic_on_axis"]["by_filter"][fname]["hellinger"] == pytest.approx(
            sum_upgraded["baseline"]["polychromatic_on_axis"]["by_filter"][fname]["hellinger"],
            rel=1e-12,
            abs=1e-12,
        )
        assert sum_reuse["long_exposure_10s"]["baseline"]["polychromatic_on_axis"]["by_filter"][fname][
            "hellinger"
        ] == pytest.approx(
            sum_upgraded["long_exposure_10s"]["baseline"]["polychromatic_on_axis"]["by_filter"][fname]["hellinger"],
            rel=1e-12,
            abs=1e-12,
        )


@pytest.mark.ddp
def test_psfr_eval_polychromatic_baseline_two_rank_gloo_ddp_parity(tmp_path: Path) -> None:
    """Task 1.2: 1-rank vs 2-rank gloo DDP parity (rtol=1e-6, atol=1e-7) for polychromatic Mean-PSF baseline (0.2s & 10s)."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import torch.multiprocessing as mp
    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for polychromatic baseline DDP parity test")

    port = _require_loopback_tcp_port()

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    obs_root = tmp_path / "obs_poly_ddp"
    for k in range(4):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"polyddp_run_{k}",
            campaign="reference_profile",
            profile_ids=["good", "moderate", "bad", "good"][k : k + 1],
            observation_index=k,
            zenith_angle_deg=0.0,
            wind_speed_scale=1.0,
            wind_speed_m_s=[7.0 + 2.5 * k],
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=7400 + k,
            include_long_exposures=True,
        )
    idx_dir = tmp_path / "idx_poly_ddp"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    train_csv = idx_dir / "train.csv"
    val_csv = idx_dir / "val.csv"

    ckpt = tmp_path / "unified_poly_ddp.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=43,
        )
    )

    out_1r = tmp_path / "eval_1r"
    cache_1r = tmp_path / "cache_1r.npz"
    tb_1r = tmp_path / "tb_1r"
    sum_1r = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=train_csv,
            baseline_cache=cache_1r,
            tb_logdir=tb_1r,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )

    out_2r = tmp_path / "eval_2r"
    cache_2r = tmp_path / "cache_2r.npz"
    tb_2r_root = tmp_path / "tb_2r"
    ddp_args: dict[str, object] = dict(
        manifest=val_csv,
        checkpoint=ckpt,
        output_dir=out_2r,
        train_manifest=train_csv,
        baseline_cache=cache_2r,
        require_long_exposures=True,
        query_chunk=8,
        frame_chunk=2,
        device="cpu",
    )
    mp.spawn(_ddp_psfr_eval_tb_worker, args=(2, port, ddp_args, tb_2r_root), nprocs=2, join=True)

    sum_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    with np.load(cache_1r, allow_pickle=False) as c1, np.load(cache_2r, allow_pickle=False) as c2:
        np.testing.assert_allclose(c2["mean_psf_stamps"], c1["mean_psf_stamps"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(
            c2["mean_polychromatic_on_axis_stamps"],
            c1["mean_polychromatic_on_axis_stamps"],
            rtol=1e-6,
            atol=1e-7,
        )

    for sec_1r, sec_2r in (
        (sum_1r["baseline"]["polychromatic_on_axis"], sum_2r["baseline"]["polychromatic_on_axis"]),
        (
            sum_1r["long_exposure_10s"]["baseline"]["polychromatic_on_axis"],
            sum_2r["long_exposure_10s"]["baseline"]["polychromatic_on_axis"],
        ),
    ):
        for fname in ("IRCS_J", "IRCS_H", "IRCS_Kp"):
            for k in (
                "hellinger",
                "radial_dex_core",
                "radial_dex_super_nyquist_wings",
                "mtf_rel_error",
                "strehl",
                "strehl_true",
                "strehl_abs_error",
                "fwhm_mas",
                "fwhm_true_mas",
                "fwhm_abs_error_mas",
            ):
                assert sec_2r["by_filter"][fname][k] == pytest.approx(
                    sec_1r["by_filter"][fname][k], rel=1e-6, abs=1e-7
                )

    for npz_name in ("metrics.npz", "metrics_10s.npz"):
        with np.load(out_1r / npz_name, allow_pickle=False) as m1, np.load(
            out_2r / npz_name, allow_pickle=False
        ) as m2:
            for k in (
                "baseline_polychromatic_hellinger",
                "baseline_polychromatic_strehl_abs_error",
                "baseline_polychromatic_radial_dex_by_filter",
                "baseline_polychromatic_mtf_rel_error_curve_by_filter",
            ):
                np.testing.assert_allclose(m2[k], m1[k], rtol=1e-6, atol=1e-7)


def test_psfr_eval_10s_turbulence_ho_openloop_invariance_regimes_and_probe_counts(
    tmp_path: Path,
) -> None:
    """Task 2.1: Analytical tip-tilt & command-mode zero invariance of target_ho_openloop_rms_nm, tertiles, per-obs curves, and probe bin counts."""
    import json
    from types import SimpleNamespace
    import numpy as np
    from ultimate_project.cli import main as cli_main
    from ultimate_project.data.specula import (
        exposure_pupil,
        exposure_residual_phase,
        read_supervised_exposures,
    )
    from ultimate_project.evaluation.psfr_eval import evaluate_phase_window, run_psfr_eval
    from ultimate_project.models import ExposureConfig, PSFReconstructionTransformer
    from ultimate_project.training import run_psfr_train
    from ultimate_project.training.psfr_telemetry import _capture_supervised_probe

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for 10s turbulence coordinate test")

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    pupil_f32 = pupil_f64.astype(np.float32)

    # 1. Build 4 loose-directory observations (1 train + 3 val) with distinct high-order DM amplitudes & wind speeds.
    def _write_loose_obs(
        obs_dir: Path,
        *,
        run_id: str,
        campaign: str,
        ho_amp_nm: float,
        tt_offset_nm: tuple[float, float],
        max_wind: float | None,
        zenith_deg: float,
        wind_scale: float,
        interp_alpha: float | None,
        profile_ids: list[str],
        seed: int,
        write_obs_json: bool = True,
    ) -> list[Path]:
        rng = np.random.default_rng(seed)
        ds_dir = obs_dir / "dataset"
        win_dirs: list[Path] = []
        n_win = 2
        t_steps = 2
        modes = 702
        cum_j: np.ndarray | None = None
        cum_k: np.ndarray | None = None
        for w_i in range(n_win):
            w_dir = ds_dir / f"window_{w_i:04d}"
            _write_mini_supervised_specula_exposure(
                w_dir,
                torch.from_numpy(pupil_f32),
                seed=seed + 10 * w_i,
                run_id=run_id,
                t_steps=t_steps,
                n_fields=8,
                with_probe=False,
            )
            # Overwrite dm_commands.npy with controlled tip-tilt (m in {0, 1}) and HO (m >= 2) amplitudes.
            dm = np.zeros((t_steps, modes), dtype=np.float32)
            dm[:, 0] = float(tt_offset_nm[0]) + rng.normal(0.0, 5.0, size=t_steps).astype(np.float32)
            dm[:, 1] = float(tt_offset_nm[1]) + rng.normal(0.0, 5.0, size=t_steps).astype(np.float32)
            dm[:, 2:] = rng.normal(0.0, ho_amp_nm / math.sqrt(modes - 2), size=(t_steps, modes - 2)).astype(
                np.float32
            )
            np.save(w_dir / "dm_commands.npy", dm)
            meta_w = json.loads((w_dir / "meta.json").read_text(encoding="utf-8"))
            meta_w["campaign"] = campaign
            (w_dir / "meta.json").write_text(json.dumps(meta_w), encoding="utf-8")

            j_w = np.load(w_dir / "psf_j.npy").astype(np.float64)
            k_w = np.load(w_dir / "psf_k.npy").astype(np.float64)
            cum_j = j_w.copy() if cum_j is None else (cum_j + j_w)
            cum_k = k_w.copy() if cum_k is None else (cum_k + k_w)
            win_dirs.append(w_dir)

        assert cum_j is not None and cum_k is not None
        long_dir = ds_dir / "long_exposures"
        long_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("field_ids.npy", "field_xy_arcsec.npy", "pupil.npy"):
            np.save(long_dir / fn, np.load(win_dirs[0] / fn))
        np.save(long_dir / "psf_j.npy", (cum_j / float(n_win)).astype(np.float32))
        np.save(long_dir / "psf_k.npy", (cum_k / float(n_win)).astype(np.float32))
        (long_dir / "meta.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "campaign": campaign,
                    "sample_kind": "long_psf",
                    "n_frames": n_win * t_steps,
                }
            ),
            encoding="utf-8",
        )
        if write_obs_json:
            obs_meta: dict[str, object] = {
                "campaign": campaign,
                "profile_ids": profile_ids,
                "zenith_angle_deg": zenith_deg,
                "wind_speed_scale": wind_scale,
                "interpolation_alpha": interp_alpha,
            }
            if max_wind is not None:
                obs_meta["wind_speed_m_s"] = [0.5 * max_wind, max_wind]
            (obs_dir / "observation.json").write_text(json.dumps(obs_meta), encoding="utf-8")
        return win_dirs

    tr_wins = _write_loose_obs(
        tmp_path / "obs_tr_0",
        run_id="turb_tr_0",
        campaign="reference_profile",
        ho_amp_nm=40.0,
        tt_offset_nm=(20.0, -15.0),
        max_wind=9.0,
        zenith_deg=0.0,
        wind_scale=1.0,
        interp_alpha=None,
        profile_ids=["good"],
        seed=8100,
    )
    # Intentionally order val observations non-monotonically (moderate, strong, weak) to exercise mergesort tertiles!
    val_specs = (
        ("turb_va_mod", "intermediate_profile", 85.0, (30.0, -25.0), 14.0, 30.0, 1.0, 0.35, ["good", "moderate"], 8200),
        ("turb_va_str", "reference_profile", 220.0, (15.0, 40.0), 21.0, 60.0, 2.0, None, ["bad"], 8300),
        ("turb_va_wk", "reference_profile", 20.0, (50.0, -10.0), 6.0, 0.0, 0.5, None, ["good"], 8400),
    )
    val_wins_by_obs: list[list[Path]] = []
    for i, (rid, camp, ho_nm, tt_nm, wind, zen, wscale, alpha, pids, seed) in enumerate(val_specs):
        val_wins_by_obs.append(
            _write_loose_obs(
                tmp_path / f"obs_va_{i}",
                run_id=rid,
                campaign=camp,
                ho_amp_nm=ho_nm,
                tt_offset_nm=tt_nm,
                max_wind=wind,
                zenith_deg=zen,
                wind_scale=wscale,
                interp_alpha=alpha,
                profile_ids=pids,
                seed=seed,
            )
        )

    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    train_csv.write_text("\n".join(["exposure_dir"] + [str(p) for p in tr_wins]) + "\n", encoding="utf-8")
    val_csv.write_text(
        "\n".join(["exposure_dir"] + [str(p) for wins in val_wins_by_obs for p in wins]) + "\n",
        encoding="utf-8",
    )

    eval_dev = str(_best_test_device())
    ckpt_real = tmp_path / "unified_turb_real.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt_real,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device=eval_dev,
            seed=47,
        )
    )
    # Create a tiny pixel_softmax checkpoint (and its --command-mode zero clone) for fast invariance checks.
    ckpt_pix_real = tmp_path / "pix_turb_real.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt_pix_real,
            no_probes=True,
            psf_head="pixel_softmax",
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device=eval_dev,
            seed=48,
        )
    )
    ckpt_zero = tmp_path / "pix_turb_zero.pt"
    saved_pix = torch.load(ckpt_pix_real, map_location="cpu", weights_only=True)
    saved_zero = dict(saved_pix)
    saved_zero["settings"] = dict(saved_pix["settings"])
    saved_zero["settings"]["command_mode"] = "zero"
    torch.save(saved_zero, ckpt_zero)

    # Verify in-training _capture_supervised_probe exports exact int64 radial_bin_counts & mtf_bin_counts.
    saved_real = torch.load(ckpt_real, map_location="cpu", weights_only=True)
    probe_cfg = ExposureConfig(**saved_real["settings"]["config"])
    probe_model = PSFReconstructionTransformer(pupil_f32, probe_cfg).eval()
    probe_model.load_state_dict(saved_real["model"], strict=True)
    train_probe = _capture_supervised_probe(
        probe_model,
        val_wins_by_obs[0][0],
        pupil_f32,
        [],
        probe_cfg.modes,
        cadence_s=0.002,
        command_delay_steps=1,
        command_mode="real",
        step_idx=1,
        epoch_one_based=1,
        lr=1e-4,
        schedule_phase="stable",
        device=torch.device("cpu"),
    )
    assert train_probe["radial_bin_counts"].dtype == np.int64
    assert int(train_probe["radial_bin_counts"].sum()) == 128 * 128
    assert train_probe["mtf_bin_counts"].dtype == np.int64
    assert int(train_probe["mtf_bin_counts"].sum()) == 128 * 128 - 1

    # 2. Evaluate under command_mode="real" with wide-field + polychromatic baseline.
    out_real = tmp_path / "eval_real"
    sum_real = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt_real,
            output_dir=out_real,
            train_manifest=train_csv,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )

    # Strict RFC 8259 JSON check (rejects NaN / Infinity tokens).
    def _reject_nonfinite(tok: str) -> None:
        raise AssertionError(f"Non-RFC8259 JSON constant found: {tok}")

    parsed_json = json.loads((out_real / "summary.json").read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    assert "by_turbulence_regime" in parsed_json["long_exposure_10s"]

    # Check probe_10s.npz bin counts.
    with np.load(out_real / "probe_10s.npz", allow_pickle=False) as p10:
        assert p10["radial_bin_counts"].dtype == np.int64
        assert int(p10["radial_bin_counts"].sum()) == 128 * 128
        assert p10["mtf_bin_counts"].dtype == np.int64
        assert int(p10["mtf_bin_counts"].sum()) == 128 * 128 - 1

    # Compute exact analytical ground-truth DM & phase coordinates for all 3 val observations.
    exp_dm_all: list[float] = []
    exp_dm_ho: list[float] = []
    exp_phase_rms: list[float] = []
    exp_ho_ol: list[float] = []
    for wins in val_wins_by_obs:
        tot_sq = 0.0
        ho_sq = 0.0
        ph_sum = 0.0
        tot_f = 0
        for w_dir in wins:
            dm_w = np.load(w_dir / "dm_commands.npy").astype(np.float64)
            ph_w = exposure_residual_phase(w_dir, dtype=np.float32)
            t_w = int(len(ph_w))
            tot_sq += float(np.sum(dm_w * dm_w))
            ho_sq += float(np.sum(dm_w[:, 2:] * dm_w[:, 2:]))
            ph_sum += float(t_w) * evaluate_phase_window(np.zeros_like(ph_w), ph_w, pupil_f32)["phase_rms_rad"]
            tot_f += t_w
        dm_all_v = math.sqrt(tot_sq / float(tot_f))
        dm_ho_v = math.sqrt(ho_sq / float(tot_f))
        ph_v = ph_sum / float(tot_f)
        ho_ol_v = math.hypot(dm_ho_v, ph_v * (1250.0 / (2.0 * math.pi)))
        exp_dm_all.append(dm_all_v)
        exp_dm_ho.append(dm_ho_v)
        exp_phase_rms.append(ph_v)
        exp_ho_ol.append(ho_ol_v)

    with np.load(out_real / "metrics_10s.npz", allow_pickle=False) as m10:
        ho_real = m10["target_ho_openloop_rms_nm"].copy()
        dm_real = m10["target_dm_opd_rms_nm"].copy()
        ph_real = m10["target_phase_rms_rad"].copy()
        assert ho_real.dtype == np.float32 and dm_real.dtype == np.float32 and ph_real.dtype == np.float32
        np.testing.assert_allclose(ho_real, np.asarray(exp_ho_ol, dtype=np.float32), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(dm_real, np.asarray(exp_dm_all, dtype=np.float32), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(ph_real, np.asarray(exp_phase_rms, dtype=np.float32), rtol=1e-6, atol=1e-6)

        np.testing.assert_allclose(m10["max_wind_mps"], np.array([14.0, 21.0, 6.0], dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(m10["zenith_angle_deg"], np.array([30.0, 60.0, 0.0], dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(m10["wind_speed_scale"], np.array([1.0, 2.0, 0.5], dtype=np.float32), atol=1e-6)
        assert math.isclose(float(m10["interpolation_alpha"][0]), 0.35, abs_tol=1e-6)
        assert math.isnan(float(m10["interpolation_alpha"][1]))
        assert math.isnan(float(m10["interpolation_alpha"][2]))
        assert list(m10["profile_label"].tolist()) == ["good+moderate", "bad", "good"]
        assert list(m10["turbulence_regime_labels"].tolist()) == ["moderate", "strong", "weak"]

        # Per-observation [N_obs, ...] wide-field and polychromatic curve mean parity.
        for prefix in ("model", "baseline"):
            rad_obs = m10[f"{prefix}_radial_dex_by_obs_band_zone"]
            mtf_obs = m10[f"{prefix}_mtf_rel_error_curve_by_obs_band_zone"]
            assert rad_obs.dtype == np.float32 and rad_obs.shape == (3, 2, 5, 47)
            assert mtf_obs.dtype == np.float32 and mtf_obs.shape[:3] == (3, 2, 5)
            np.testing.assert_allclose(
                np.mean(rad_obs, axis=0), m10[f"{prefix}_radial_dex_by_band_zone"], rtol=1e-5, atol=1e-6
            )
            np.testing.assert_allclose(
                np.mean(mtf_obs, axis=0), m10[f"{prefix}_mtf_rel_error_curve_by_band_zone"], rtol=1e-5, atol=1e-6
            )

        for p_pref in ("polychromatic_", "baseline_polychromatic_"):
            p_rad_obs = m10[f"{p_pref}radial_dex_by_obs_filter"]
            p_mtf_obs = m10[f"{p_pref}mtf_rel_error_curve_by_obs_filter"]
            assert p_rad_obs.dtype == np.float32 and p_rad_obs.shape[:2] == (3, 3)
            assert p_mtf_obs.dtype == np.float32 and p_mtf_obs.shape[:2] == (3, 3)
            p_rad_ref = m10[f"{p_pref}radial_dex_by_filter"]
            p_mtf_ref = m10[f"{p_pref}mtf_rel_error_curve_by_filter"]
            valid_r = np.isfinite(p_rad_ref)
            valid_m = np.isfinite(p_mtf_ref)
            np.testing.assert_allclose(np.mean(p_rad_obs, axis=0)[valid_r], p_rad_ref[valid_r], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(np.mean(p_mtf_obs, axis=0)[valid_m], p_mtf_ref[valid_m], rtol=1e-5, atol=1e-6)
            assert bool(np.isnan(p_rad_obs[:, ~valid_r]).all()) or bool(valid_r.all())

    # Check monotonic non-overlapping tertile bounds & full regime structure.
    regimes = sum_real["long_exposure_10s"]["by_turbulence_regime"]
    assert list(regimes.keys()) == ["weak", "moderate", "strong"]
    assert regimes["weak"]["run_ids"] == ["turb_va_wk"]
    assert regimes["moderate"]["run_ids"] == ["turb_va_mod"]
    assert regimes["strong"]["run_ids"] == ["turb_va_str"]
    assert regimes["weak"]["ho_openloop_rms_nm_min"] <= regimes["weak"]["ho_openloop_rms_nm_max"]
    assert regimes["weak"]["ho_openloop_rms_nm_max"] < regimes["moderate"]["ho_openloop_rms_nm_min"]
    assert regimes["moderate"]["ho_openloop_rms_nm_max"] < regimes["strong"]["ho_openloop_rms_nm_min"]
    for rname in ("weak", "moderate", "strong"):
        rsec = regimes[rname]
        assert rsec["count"] == 1
        assert math.isfinite(rsec["ho_openloop_rms_nm_mean"])
        assert math.isfinite(rsec["target_phase_rms_rad_mean"])
        assert math.isfinite(rsec["max_wind_mps_mean"])
        assert "phase" in rsec["model"] and "psf" in rsec["model"] and "polychromatic_on_axis" in rsec["model"]
        assert "psf" in rsec["baseline"] and "polychromatic_on_axis" in rsec["baseline"]

    # 3. Exact invariance of target_ho_openloop_rms_nm & target_dm_opd_rms_nm under --command-mode zero.
    out_zero = tmp_path / "eval_zero"
    run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt_zero,
            output_dir=out_zero,
            train_manifest=None,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )
    with np.load(out_zero / "metrics_10s.npz", allow_pickle=False) as m10_z:
        np.testing.assert_array_equal(m10_z["target_ho_openloop_rms_nm"], ho_real)
        np.testing.assert_array_equal(m10_z["target_dm_opd_rms_nm"], dm_real)
        np.testing.assert_array_equal(m10_z["target_phase_rms_rad"], ph_real)

    # 4. Analytical invariance to huge tip-tilt DM mode perturbations (m in {0, 1}) while target_dm_opd_rms_nm increases analytically!
    delta_tt_0, delta_tt_1 = 900.0, -600.0
    expected_dm_perturbed: list[float] = []
    for obs_i, wins in enumerate(val_wins_by_obs):
        tot_sq_p = 0.0
        tot_f_p = 0
        for w_dir in wins:
            dm_w = np.load(w_dir / "dm_commands.npy").astype(np.float32)
            dm_w[:, 0] = dm_w[:, 0] + float(delta_tt_0)
            dm_w[:, 1] = dm_w[:, 1] + float(delta_tt_1)
            np.save(w_dir / "dm_commands.npy", dm_w)
            dm_64 = dm_w.astype(np.float64)
            tot_sq_p += float(np.sum(dm_64 * dm_64))
            tot_f_p += int(dm_w.shape[0])
        expected_dm_perturbed.append(math.sqrt(tot_sq_p / float(tot_f_p)))

    out_tt = tmp_path / "eval_tt_perturbed"
    sum_tt = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt_pix_real,
            output_dir=out_tt,
            train_manifest=None,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )
    with np.load(out_tt / "metrics_10s.npz", allow_pickle=False) as m10_tt:
        # Strict invariance (atol=1e-7) of target_ho_openloop_rms_nm!
        np.testing.assert_allclose(m10_tt["target_ho_openloop_rms_nm"], ho_real, rtol=0.0, atol=1e-7)
        # Strict analytical quadrature increase of target_dm_opd_rms_nm!
        assert bool((m10_tt["target_dm_opd_rms_nm"] > dm_real + 500.0).all())
        np.testing.assert_allclose(
            m10_tt["target_dm_opd_rms_nm"],
            np.asarray(expected_dm_perturbed, dtype=np.float32),
            rtol=1e-6,
            atol=1e-4,
        )
    for rname in ("weak", "moderate", "strong"):
        assert sum_tt["long_exposure_10s"]["by_turbulence_regime"][rname]["ho_openloop_rms_nm_mean"] == pytest.approx(
            regimes[rname]["ho_openloop_rms_nm_mean"], rel=0.0, abs=1e-7
        )

    # 5. Missing observation.json / max_wind_mps fallback: NaN in NPZ, None in JSON (valid RFC 8259), N_obs < 3 omits empty regimes.
    nowind_wins = _write_loose_obs(
        tmp_path / "obs_nowind",
        run_id="turb_nowind_0",
        campaign="reference_profile",
        ho_amp_nm=50.0,
        tt_offset_nm=(10.0, 10.0),
        max_wind=None,
        zenith_deg=0.0,
        wind_scale=1.0,
        interp_alpha=None,
        profile_ids=["good"],
        seed=8500,
        write_obs_json=False,
    )
    nowind_csv = tmp_path / "nowind.csv"
    nowind_csv.write_text("\n".join(["exposure_dir"] + [str(p) for p in nowind_wins]) + "\n", encoding="utf-8")
    out_nowind = tmp_path / "eval_nowind"
    sum_nw = run_psfr_eval(
        SimpleNamespace(
            manifest=nowind_csv,
            checkpoint=ckpt_pix_real,
            output_dir=out_nowind,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device=eval_dev,
        )
    )
    json.loads((out_nowind / "summary.json").read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    nw_reg = sum_nw["long_exposure_10s"]["by_turbulence_regime"]
    assert list(nw_reg.keys()) == ["weak"]
    assert nw_reg["weak"]["max_wind_mps_mean"] is None
    with np.load(out_nowind / "metrics_10s.npz", allow_pickle=False) as m10_nw:
        assert math.isnan(float(m10_nw["max_wind_mps"][0]))
        assert math.isnan(float(m10_nw["zenith_angle_deg"][0]))
        assert str(m10_nw["profile_label"][0]) == ""

    # 6. Indexed .tar path (obs_stats_and_offsets.npz["window_dm_sum_sq"]) parity with raw dm_commands.npy & command_mode='zero'.
    from ultimate_project.data.specula import SpeculaEvalDataset, _load_index_npz, coerce_exposure_ref

    idx_obs_root = tmp_path / "obs_idx_dm"
    for k in range(3):
        _write_synthetic_specula_obs_tree(
            idx_obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"idxdm_run_{k}",
            campaign="reference_profile",
            profile_ids=["good", "moderate", "bad"][k : k + 1],
            observation_index=k,
            zenith_angle_deg=float(15 * k),
            wind_speed_scale=1.0,
            wind_speed_m_s=[7.0 + 4.0 * k],
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=8600 + k,
            include_long_exposures=True,
        )
    idx_out = tmp_path / "idx_dm_out"
    assert cli_main(["psfr", "index", str(idx_obs_root), "--output-dir", str(idx_out)]) == 0
    idx_val_recs = read_supervised_exposures(idx_out / "val.csv")
    idx_ref0 = coerce_exposure_ref(idx_val_recs[0])
    assert idx_ref0.index_file is not None and idx_ref0.index_sample_idx is not None
    idx_raw_dm_sq = np.asarray(
        _load_index_npz(idx_ref0.index_file)["raw"]["window_dm_sum_sq"][idx_ref0.index_sample_idx],
        dtype=np.float64,
    )
    ds_idx_real = SpeculaEvalDataset(idx_val_recs, pupil_f32, modes=702, command_mode="real")
    ds_idx_zero = SpeculaEvalDataset(idx_val_recs, pupil_f32, modes=702, command_mode="zero")
    s_real = ds_idx_real[0]
    s_zero = ds_idx_zero[0]
    assert bool(s_real["has_raw_dm"]) and bool(s_zero["has_raw_dm"])
    assert math.isclose(s_real["dm_total_sum_sq_nm2"], float(np.sum(idx_raw_dm_sq)), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(s_real["dm_ho_sum_sq_nm2"], float(np.sum(idx_raw_dm_sq[2:])), rel_tol=1e-12, abs_tol=1e-12)
    assert s_zero["dm_total_sum_sq_nm2"] == s_real["dm_total_sum_sq_nm2"]
    assert s_zero["dm_ho_sum_sq_nm2"] == s_real["dm_ho_sum_sq_nm2"]
    assert float(s_zero["commands"].abs().max().item()) == 0.0


@pytest.mark.ddp
def test_psfr_eval_10s_turbulence_two_rank_gloo_ddp_parity(tmp_path: Path) -> None:
    """Task 2.1: 1-rank vs 2-rank gloo DDP parity (rtol=1e-6, atol=1e-7) for 10s turbulence coords, curves, and tertiles."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import torch.multiprocessing as mp
    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.training import run_psfr_train

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for 10s turbulence DDP parity test")

    port = _require_loopback_tcp_port()

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    obs_root = tmp_path / "obs_turb_ddp"
    for k in range(5):
        _write_synthetic_specula_obs_tree(
            obs_root / "reference" / f"obs_{k:06d}",
            pupil_f64,
            run_id=f"turbddp_run_{k}",
            campaign="reference_profile" if k < 4 else "intermediate_profile",
            profile_ids=["good", "moderate", "bad", "good", "moderate"][k : k + 1],
            observation_index=k,
            zenith_angle_deg=float(15 * (k % 4)),
            wind_speed_scale=1.0,
            wind_speed_m_s=[6.0 + 3.0 * k],
            interpolation_alpha=(None if k < 4 else 0.4),
            num_windows=2,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=8700 + k,
            include_long_exposures=True,
        )
    idx_dir = tmp_path / "idx_turb_ddp"
    assert cli_main(["psfr", "index", str(obs_root), "--output-dir", str(idx_dir)]) == 0
    train_csv = idx_dir / "train.csv"
    val_csv = idx_dir / "val.csv"

    ckpt = tmp_path / "unified_turb_ddp.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_csv,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=1,
            device="cpu",
            seed=51,
        )
    )

    out_1r = tmp_path / "eval_1r"
    tb_1r = tmp_path / "tb_1r"
    sum_1r = run_psfr_eval(
        SimpleNamespace(
            manifest=val_csv,
            checkpoint=ckpt,
            output_dir=out_1r,
            train_manifest=train_csv,
            tb_logdir=tb_1r,
            require_long_exposures=True,
            query_chunk=8,
            frame_chunk=2,
            device="cpu",
        )
    )

    out_2r = tmp_path / "eval_2r"
    tb_2r_root = tmp_path / "tb_2r"
    ddp_args: dict[str, object] = dict(
        manifest=val_csv,
        checkpoint=ckpt,
        output_dir=out_2r,
        train_manifest=train_csv,
        require_long_exposures=True,
        query_chunk=8,
        frame_chunk=2,
        device="cpu",
    )
    mp.spawn(_ddp_psfr_eval_tb_worker, args=(2, port, ddp_args, tb_2r_root), nprocs=2, join=True)

    sum_2r = json.loads((out_2r / "summary.json").read_text(encoding="utf-8"))
    reg_1r = sum_1r["long_exposure_10s"]["by_turbulence_regime"]
    reg_2r = sum_2r["long_exposure_10s"]["by_turbulence_regime"]
    assert list(reg_1r.keys()) == list(reg_2r.keys())
    for rname in reg_1r:
        assert reg_2r[rname]["run_ids"] == reg_1r[rname]["run_ids"]
        for k in ("ho_openloop_rms_nm_min", "ho_openloop_rms_nm_max", "ho_openloop_rms_nm_mean", "target_phase_rms_rad_mean"):
            assert reg_2r[rname][k] == pytest.approx(reg_1r[rname][k], rel=1e-6, abs=1e-7)
        assert reg_2r[rname]["model"]["psf"]["overall"]["hellinger"] == pytest.approx(
            reg_1r[rname]["model"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
        )
        assert reg_2r[rname]["baseline"]["psf"]["overall"]["hellinger"] == pytest.approx(
            reg_1r[rname]["baseline"]["psf"]["overall"]["hellinger"], rel=1e-6, abs=1e-7
        )

    with np.load(out_1r / "metrics_10s.npz", allow_pickle=False) as m1, np.load(
        out_2r / "metrics_10s.npz", allow_pickle=False
    ) as m2:
        for k in (
            "target_ho_openloop_rms_nm",
            "target_dm_opd_rms_nm",
            "target_phase_rms_rad",
            "max_wind_mps",
            "model_radial_dex_by_obs_band_zone",
            "model_mtf_rel_error_curve_by_obs_band_zone",
            "baseline_radial_dex_by_obs_band_zone",
            "baseline_mtf_rel_error_curve_by_obs_band_zone",
            "polychromatic_radial_dex_by_obs_filter",
            "polychromatic_mtf_rel_error_curve_by_obs_filter",
            "baseline_polychromatic_radial_dex_by_obs_filter",
            "baseline_polychromatic_mtf_rel_error_curve_by_obs_filter",
        ):
            np.testing.assert_allclose(m2[k], m1[k], rtol=1e-6, atol=1e-7, equal_nan=True)


def test_task31_passband_mtf_spike_masking_unclipped_dex_sample_counts_and_miniature_fallback() -> None:
    """Task 3.1: Strict MTF passband masking, unclipped corner dex(r), N_px/N_uv alignment, tertile regimes, and miniature fallback."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np
    from ultimate_project.evaluation.psfr_eval import analytical_pixel_scale_mas, build_stamp_grid_geometry
    from ultimate_project.optics import (
        IRCS_20MAS_PIXEL_SCALE_MAS,
        SUBARU_DIAMETER_M,
        ircs_h_filter,
        ircs_j_filter,
        ircs_kp_filter,
    )
    from ultimate_project.training import (
        render_polychromatic_ircs_eval_figure,
        render_psfr_eval_figure,
        render_supervised_probe_figure,
    )

    fignums_before = list(plt.get_fignums())

    # 1. Wide-field render_psfr_eval_figure: unclipped 47-bin dex(r), strict u <= 1.0 MTF masking
    # with 1e6 out-of-band spikes injected, Weak/Moderate/Strong tertiles + Mean-PSF (<= 10 data curves/panel),
    # and exact bottom N_px(r) / N_uv(u) sample-count alignment.
    geom_wf = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    n_obs = 6
    n_rad = int(geom_wf.radial_centers_lam_d.shape[0])
    n_mtf = int(geom_wf.mtf_centers_u_norm.shape[0])
    assert n_rad == 47
    assert bool((geom_wf.mtf_centers_u_norm > 1.0).any())

    ho_rms = np.asarray([120.0, 145.0, 210.0, 240.0, 320.0, 380.0], dtype=np.float32)
    dex_obs = np.linspace(0.02, 0.14, n_obs, dtype=np.float32)[:, None, None, None] + np.linspace(
        0.0, 0.05, n_rad, dtype=np.float32
    )[None, None, None, :]
    dex_obs = np.broadcast_to(dex_obs, (n_obs, 2, 5, n_rad)).copy()
    dex_obs[:, 1] *= 0.85

    mtf_rel_obs = np.full((n_obs, 2, 5, n_mtf), 0.06, dtype=np.float32)
    mtf_rel_obs[:, :, :, ~geom_wf.mtf_passband_mask] = 1.0e6  # Huge out-of-band noise spike!
    mtf_true = np.full((2, 5, n_mtf), 0.45, dtype=np.float32)
    mtf_true[:, :, ~geom_wf.mtf_passband_mask] = 1.0e6
    mtf_pred = np.full((2, 5, n_mtf), 0.43, dtype=np.float32)
    mtf_pred[:, :, ~geom_wf.mtf_passband_mask] = 1.0e6
    b_mtf_rel = np.full((2, 5, n_mtf), 0.18, dtype=np.float32)
    b_mtf_rel[:, :, ~geom_wf.mtf_passband_mask] = 1.0e6

    wf_npz = {
        "radial_bin_centers_lam_d": geom_wf.radial_centers_lam_d.astype(np.float64),
        "mtf_bin_centers_u_norm": geom_wf.mtf_centers_u_norm.astype(np.float64),
        "mtf_passband_mask": geom_wf.mtf_passband_mask.astype(bool),
        "radial_bin_counts": geom_wf.radial_bin_counts.astype(np.int64),
        "mtf_bin_counts": geom_wf.mtf_bin_counts.astype(np.int64),
        "bands_nm": np.asarray([1250.0, 2200.0], dtype=np.float64),
        "target_ho_openloop_rms_nm": ho_rms,
        "model_radial_dex_by_band_zone": np.mean(dex_obs, axis=0),
        "model_radial_dex_by_obs_band_zone": dex_obs,
        "model_mtf_true_radial_by_band_zone": mtf_true,
        "model_mtf_pred_radial_by_band_zone": mtf_pred,
        "model_mtf_rel_error_curve_by_band_zone": np.mean(mtf_rel_obs, axis=0),
        "model_mtf_rel_error_curve_by_obs_band_zone": mtf_rel_obs,
        "baseline_radial_dex_by_band_zone": np.full((2, 5, n_rad), 0.22, dtype=np.float32),
        "baseline_mtf_rel_error_curve_by_band_zone": b_mtf_rel,
    }
    wf_sum = {
        "num_observations": n_obs,
        "total_frames_per_observation": 5000,
        "exposure_duration_s": 10.0,
        "optical_geometry": {
            "stamp_size": 128,
            "pupil_diameter_px": 256,
            "fft_size": 512,
            "patch_grid": 32,
            "core_radius_lam_d": 2.44,
            "ao_nyquist_radius_lam_d": 16.0,
            "diameter_m": SUBARU_DIAMETER_M,
        },
        "model": {"psf": {"overall": {"hellinger": 0.021}}, "phase": {"phase_rms_rad": 0.29}},
    }

    fig_wf = render_psfr_eval_figure(wf_sum, wf_npz, long_exposure_10s=True)
    try:
        assert len(fig_wf.axes) == 4
        ax_dex, ax_mtf, ax_npx, ax_nuv = fig_wf.axes
        # 6 tertile curves (J/K x W/M/S) + 2 Mean-PSF = 8 data curves (<= 10) + 2 vertical markers = 10 Line2D
        dex_data_lines = [ln for ln in ax_dex.get_lines() if len(ln.get_xdata()) > 2]
        assert len(dex_data_lines) == 8 <= 10
        for ln in dex_data_lines:
            xd = np.asarray(ln.get_xdata(), dtype=np.float64)
            assert xd.shape == (47,)
            assert float(xd[-1]) == pytest.approx(float(geom_wf.radial_centers_lam_d[-1]), abs=1e-4)

        # 2 GT MTF + 6 tertile |dMTF|/MTF + 2 Mean-PSF = 10 data curves (<= 10) + 1 vertical u=1.0 marker
        mtf_data_lines = [ln for ln in ax_mtf.get_lines() if len(ln.get_xdata()) > 2]
        assert len(mtf_data_lines) == 10
        expected_pb_n = int(geom_wf.mtf_passband_mask.sum())
        for ln in mtf_data_lines:
            xd = np.asarray(ln.get_xdata(), dtype=np.float64)
            yd = np.asarray(ln.get_ydata(), dtype=np.float64)
            assert xd.shape == (expected_pb_n,)
            assert float(np.max(xd)) <= 1.0 + 1e-6
            assert float(np.max(yd)) < 2.0  # 1e6 out-of-band spikes strictly masked!
        assert ax_mtf.get_xlim() == pytest.approx((0.0, 1.03), abs=1e-6)

        # Exact N_px(r) and passband N_uv(u) sample-count strip alignment
        npx_step = [ln for ln in ax_npx.get_lines() if len(ln.get_xdata()) > 2][0]
        np.testing.assert_allclose(npx_step.get_ydata(), geom_wf.radial_bin_counts, rtol=0.0, atol=0.0)
        nuv_step = [ln for ln in ax_nuv.get_lines() if len(ln.get_xdata()) > 2][0]
        np.testing.assert_allclose(
            nuv_step.get_ydata(), geom_wf.mtf_bin_counts[geom_wf.mtf_passband_mask], rtol=0.0, atol=0.0
        )
        labels_wf = [ln.get_label() for ln in dex_data_lines]
        assert any("Weak" in s for s in labels_wf)
        assert any("Moderate" in s for s in labels_wf)
        assert any("Strong" in s for s in labels_wf)
        assert any("Mean-PSF" in s for s in labels_wf)
    finally:
        plt.close(fig_wf)

    # 2. Polychromatic IRCS render_polychromatic_ircs_eval_figure: unclipped 59/45/35 bins,
    # per-filter u_cut passband masking with 1e6 spikes injected, tertiles + Mean-PSF, and N_px/N_uv strips.
    filters = [ircs_j_filter(), ircs_h_filter(), ircs_kp_filter()]
    geoms_ircs = []
    u_cuts = []
    for flt in filters:
        u_cut = float(flt.effective_wavelength_nm / float(flt.wavelengths_nm.min().item()))
        u_cuts.append(u_cut)
        lam_over_d_mas = 2.0 * analytical_pixel_scale_mas(
            float(flt.effective_wavelength_nm),
            diameter_m=SUBARU_DIAMETER_M,
            pupil_diameter_px=256,
            fft_size=512,
        )
        geoms_ircs.append(
            build_stamp_grid_geometry(
                128,
                pupil_diameter_px=256,
                fft_size=512,
                patch_grid=32,
                scale_lam_d_per_px=IRCS_20MAS_PIXEL_SCALE_MAS / lam_over_d_mas,
                mtf_cutoff_u_norm=u_cut,
            )
        )
    max_r_b = max(int(g.radial_centers_lam_d.shape[0]) for g in geoms_ircs)
    max_m_b = max(int(g.mtf_centers_u_norm.shape[0]) for g in geoms_ircs)
    n_f = len(filters)

    r_cen = np.full((n_f, max_r_b), np.nan, dtype=np.float64)
    r_cnt = np.full((n_f, max_r_b), -1, dtype=np.int64)
    r_dex_obs = np.full((n_obs, n_f, max_r_b), np.nan, dtype=np.float64)
    b_r_dex = np.full((n_f, max_r_b), np.nan, dtype=np.float64)

    m_cen = np.full((n_f, max_m_b), np.nan, dtype=np.float64)
    m_cnt = np.full((n_f, max_m_b), -1, dtype=np.int64)
    m_pb = np.zeros((n_f, max_m_b), dtype=bool)
    m_true = np.full((n_f, max_m_b), np.nan, dtype=np.float64)
    m_pred = np.full((n_f, max_m_b), np.nan, dtype=np.float64)
    m_err_obs = np.full((n_obs, n_f, max_m_b), np.nan, dtype=np.float64)
    b_m_err = np.full((n_f, max_m_b), np.nan, dtype=np.float64)

    for fi, g in enumerate(geoms_ircs):
        rb = int(g.radial_centers_lam_d.shape[0])
        mb = int(g.mtf_centers_u_norm.shape[0])
        r_cen[fi, :rb] = g.radial_centers_lam_d
        r_cnt[fi, :rb] = g.radial_bin_counts
        r_dex_obs[:, fi, :rb] = 0.03 + 0.01 * fi + 0.005 * np.arange(n_obs)[:, None]
        b_r_dex[fi, :rb] = 0.16 + 0.02 * fi

        m_cen[fi, :mb] = g.mtf_centers_u_norm
        m_cnt[fi, :mb] = g.mtf_bin_counts
        m_pb[fi, :mb] = g.mtf_passband_mask
        m_true[fi, :mb] = np.where(g.mtf_passband_mask, 0.5, 1.0e6)
        m_pred[fi, :mb] = np.where(g.mtf_passband_mask, 0.48, 1.0e6)
        m_err_obs[:, fi, :mb] = np.where(g.mtf_passband_mask, 0.05 + 0.01 * fi, 1.0e6)
        b_m_err[fi, :mb] = np.where(g.mtf_passband_mask, 0.22 + 0.01 * fi, 1.0e6)

    ircs_npz = {
        "target_ho_openloop_rms_nm": ho_rms,
        "polychromatic_filter_names": np.asarray([f.name for f in filters]),
        "polychromatic_effective_wavelength_nm": np.asarray([f.effective_wavelength_nm for f in filters], dtype=np.float64),
        "polychromatic_pixel_scale_mas": np.asarray([IRCS_20MAS_PIXEL_SCALE_MAS] * n_f, dtype=np.float64),
        "polychromatic_radial_bin_centers_lam_d_by_filter": r_cen,
        "polychromatic_radial_bin_counts_by_filter": r_cnt,
        "polychromatic_radial_dex_by_filter": np.mean(r_dex_obs, axis=0),
        "polychromatic_radial_dex_by_obs_filter": r_dex_obs,
        "polychromatic_mtf_bin_centers_u_norm_by_filter": m_cen,
        "polychromatic_mtf_bin_counts_by_filter": m_cnt,
        "polychromatic_mtf_passband_mask_by_filter": m_pb,
        "polychromatic_mtf_cutoff_u_norm": np.asarray(u_cuts, dtype=np.float64),
        "polychromatic_mtf_true_radial_by_filter": m_true,
        "polychromatic_mtf_pred_radial_by_filter": m_pred,
        "polychromatic_mtf_rel_error_curve_by_filter": np.mean(m_err_obs, axis=0),
        "polychromatic_mtf_rel_error_curve_by_obs_filter": m_err_obs,
        "baseline_polychromatic_filter_names": np.asarray([f.name for f in filters]),
        "baseline_polychromatic_radial_bin_centers_lam_d_by_filter": r_cen,
        "baseline_polychromatic_radial_dex_by_filter": b_r_dex,
        "baseline_polychromatic_mtf_bin_centers_u_norm_by_filter": m_cen,
        "baseline_polychromatic_mtf_passband_mask_by_filter": m_pb,
        "baseline_polychromatic_mtf_rel_error_curve_by_filter": b_m_err,
    }
    ircs_sum = {
        "num_observations": n_obs,
        "total_frames_per_observation": 5000,
        "exposure_duration_s": 10.0,
        "optical_geometry": {"core_radius_lam_d": 2.44, "ao_nyquist_radius_lam_d": 16.0, "diameter_m": SUBARU_DIAMETER_M},
        "polychromatic_on_axis": {"overall": {"hellinger": 0.015, "mtf_rel_error": 0.04}},
    }

    fig_ircs = render_polychromatic_ircs_eval_figure(ircs_sum, ircs_npz)
    try:
        assert len(fig_ircs.axes) == 4
        ax_d, ax_m, ax_nr, ax_nm = fig_ircs.axes
        assert ax_m.get_xlim() == pytest.approx((0.0, 1.03), abs=1e-5)
        for ln in ax_m.get_lines():
            if len(ln.get_xdata()) > 2:
                xd = np.asarray(ln.get_xdata(), dtype=np.float64)
                yd = np.asarray(ln.get_ydata(), dtype=np.float64)
                assert float(np.max(xd)) <= 1.0 + 1e-6
                assert float(np.max(yd)) < 2.0  # 1e6 out-of-band spikes strictly masked!
        nr_steps = [ln for ln in ax_nr.get_lines() if len(ln.get_xdata()) > 2]
        nm_steps = [ln for ln in ax_nm.get_lines() if len(ln.get_xdata()) > 2]
        assert [len(ln.get_xdata()) for ln in nr_steps] == [59, 45, 35]
        for fi, g in enumerate(geoms_ircs):
            np.testing.assert_allclose(nr_steps[fi].get_ydata(), g.radial_bin_counts, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(
                nm_steps[fi].get_xdata(),
                np.linspace(0.0, 1.0, int(g.mtf_passband_mask.sum()) + 1),
                rtol=0.0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                nm_steps[fi].get_ydata()[:-1],
                g.mtf_bin_counts[g.mtf_passband_mask],
                rtol=0.0,
                atol=0.0,
            )
        ircs_labels = [ln.get_label() for ln in ax_d.get_lines()]
        assert any("Weak" in s for s in ircs_labels) and any("Mean-PSF IRCS_H" in s for s in ircs_labels)
    finally:
        plt.close(fig_ircs)

    # 3. Supervised probe figure: strict mtf_passband_mask clipping (with 1e6 spikes out to u=1.39) + twinx() counts.
    probe_full = {
        "global_step": np.int64(100),
        "epoch": np.int64(1),
        "lr": np.float32(1e-4),
        "schedule_phase": np.asarray("eval_10s"),
        "bands_nm": np.asarray([1250.0, 2200.0], dtype=np.float32),
        "phase_true_mid_j_rad": np.zeros((16, 16), dtype=np.float16),
        "phase_pred_mid_j_rad": np.full((16, 16), 0.1, dtype=np.float16),
        "psf_true_panel": np.full((2, 2, 16, 16), 1e-3, dtype=np.float32),
        "psf_pred_panel": np.full((2, 2, 16, 16), 1e-3, dtype=np.float32),
        "radial_bin_centers_lam_d": geom_wf.radial_centers_lam_d.astype(np.float32),
        "radial_bin_counts": geom_wf.radial_bin_counts.astype(np.int64),
        "radial_dex_j": np.full(47, 0.03, dtype=np.float32),
        "radial_dex_k": np.full(47, 0.02, dtype=np.float32),
        "mtf_bin_centers_u_norm": geom_wf.mtf_centers_u_norm.astype(np.float32),
        "mtf_bin_counts": geom_wf.mtf_bin_counts.astype(np.int64),
        "mtf_passband_mask": geom_wf.mtf_passband_mask.astype(bool),
        "mtf_true_on_axis_j": np.where(geom_wf.mtf_passband_mask, 0.5, 1.0e6).astype(np.float32),
        "mtf_pred_on_axis_j": np.where(geom_wf.mtf_passband_mask, 0.48, 1.0e6).astype(np.float32),
        "mtf_rel_error_j": np.where(geom_wf.mtf_passband_mask, 0.04, 1.0e6).astype(np.float32),
    }
    fig_pr = render_supervised_probe_figure(probe_full, long_exposure_10s=True)
    try:
        # 2x3 main subplots (6) + 4 colorbars + 2 muted twinx() overlays = 12 axes
        assert len(fig_pr.axes) == 12
        ax_pr_dex = fig_pr.axes[4]
        ax_pr_mtf = fig_pr.axes[5]
        assert len(ax_pr_dex.get_lines()[0].get_xdata()) == 47
        assert ax_pr_mtf.get_xlim() == pytest.approx((0.0, 1.05), abs=1e-6)
        for ln in ax_pr_mtf.get_lines()[:3]:
            xd = np.asarray(ln.get_xdata(), dtype=np.float64)
            yd = np.asarray(ln.get_ydata(), dtype=np.float64)
            assert xd.shape == (int(geom_wf.mtf_passband_mask.sum()),)
            assert float(np.max(xd)) <= 1.0 + 1e-6
            assert float(np.max(yd)) < 2.0
    finally:
        plt.close(fig_pr)

    # 4. Miniature 8-bin synthetic dict fallback across all 3 renderers (gracefully omits strips/twinx)
    mini_wf_npz = {
        "radial_bin_centers_lam_d": np.linspace(0.5, 20.0, 8, dtype=np.float64),
        "mtf_bin_centers_u_norm": np.linspace(0.1, 1.2, 8, dtype=np.float64),
        "model_radial_dex_by_band_zone": np.full((2, 5, 8), 0.04, dtype=np.float64),
        "model_mtf_true_radial_by_band_zone": np.full((2, 5, 8), 0.5, dtype=np.float64),
        "model_mtf_pred_radial_by_band_zone": np.full((2, 5, 8), 0.48, dtype=np.float64),
        "model_mtf_rel_error_curve_by_band_zone": np.full((2, 5, 8), 0.04, dtype=np.float64),
    }
    fig_mini_wf = render_psfr_eval_figure({"num_exposures": 2}, mini_wf_npz)
    try:
        assert len(fig_mini_wf.axes) == 2
    finally:
        plt.close(fig_mini_wf)

    mini_poly_npz = {
        "polychromatic_filter_names": np.asarray(["CUSTOM_8"]),
        "polychromatic_effective_wavelength_nm": np.asarray([1600.0], dtype=np.float64),
        "polychromatic_pixel_scale_mas": np.asarray([25.0], dtype=np.float64),
        "polychromatic_radial_bin_centers_lam_d_by_filter": np.linspace(0.5, 20.0, 8)[None, :],
        "polychromatic_radial_dex_by_filter": np.full((1, 8), 0.04),
        "polychromatic_mtf_bin_centers_u_norm_by_filter": np.linspace(0.1, 1.2, 8)[None, :],
        "polychromatic_mtf_true_radial_by_filter": np.full((1, 8), 0.5),
        "polychromatic_mtf_pred_radial_by_filter": np.full((1, 8), 0.48),
        "polychromatic_mtf_rel_error_curve_by_filter": np.full((1, 8), 0.04),
    }
    fig_mini_poly = render_polychromatic_ircs_eval_figure({"num_exposures": 2}, mini_poly_npz)
    try:
        assert len(fig_mini_poly.axes) == 2
    finally:
        plt.close(fig_mini_poly)

    mini_probe = dict(probe_full)
    mini_probe.pop("radial_bin_counts")
    mini_probe.pop("mtf_bin_counts")
    mini_probe.pop("mtf_passband_mask")
    mini_probe["radial_bin_centers_lam_d"] = np.linspace(0.5, 20.0, 8, dtype=np.float32)
    mini_probe["radial_dex_j"] = np.full(8, 0.04, dtype=np.float32)
    mini_probe["radial_dex_k"] = np.full(8, 0.03, dtype=np.float32)
    mini_probe["mtf_bin_centers_u_norm"] = np.linspace(0.1, 1.2, 8, dtype=np.float32)
    mini_probe["mtf_true_on_axis_j"] = np.full(8, 0.5, dtype=np.float32)
    mini_probe["mtf_pred_on_axis_j"] = np.full(8, 0.48, dtype=np.float32)
    mini_probe["mtf_rel_error_j"] = np.full(8, 0.04, dtype=np.float32)
    fig_mini_pr = render_supervised_probe_figure(mini_probe)
    try:
        assert len(fig_mini_pr.axes) == 10  # 2x3 + 4 colorbars, no twinx() on 8-bin miniature probe
    finally:
        plt.close(fig_mini_pr)
    assert list(plt.get_fignums()) == fignums_before


def test_task31_turbulence_figure_modes_and_standalone_png_pdf_exports_without_tb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 3.1: render_turbulence_eval_figure modes + standalone Type-42 PDF/PNG export without tensorboard and omitted on 0.2s-only."""
    import sys
    from types import SimpleNamespace
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    import numpy as np
    from ultimate_project.cli import main as cli_main
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval
    from ultimate_project.training import (
        EVAL_TURBULENCE_10S_FIGURE_TAG,
        render_turbulence_eval_figure,
        run_psfr_train,
    )

    assert EVAL_TURBULENCE_10S_FIGURE_TAG == "eval/turbulence_10s"
    fignums_before = list(plt.get_fignums())

    def _collect_strings(fig: Any) -> str:
        chunks: list[str] = []
        if getattr(fig, "_suptitle", None) is not None:
            chunks.append(fig._suptitle.get_text())
        for ax in fig.axes:
            chunks.append(ax.get_title())
            chunks.append(ax.get_xlabel())
            chunks.append(ax.get_ylabel())
            leg = ax.get_legend()
            if leg is not None:
                chunks.extend(t.get_text() for t in leg.get_texts())
        return "\n".join(chunks)

    n_obs = 6
    base_turb_npz = {
        "target_ho_openloop_rms_nm": np.asarray([110.0, 150.0, 210.0, 260.0, 340.0, 410.0], dtype=np.float32),
        "target_phase_rms_rad": np.asarray([0.30, 0.36, 0.44, 0.52, 0.65, 0.78], dtype=np.float32),
        "phase_rms_rad": np.asarray([0.14, 0.17, 0.21, 0.25, 0.32, 0.40], dtype=np.float32),
        "max_wind_mps": np.asarray([6.5, 10.0, 14.0, 18.0, 22.0, 26.0], dtype=np.float32),
        "model_hellinger": np.full((n_obs, 2, 8), 0.02, dtype=np.float32),
        "baseline_hellinger": np.full((n_obs, 2, 8), 0.08, dtype=np.float32),
        "model_radial_dex_core": np.full((n_obs, 2, 8), 0.025, dtype=np.float32),
        "model_radial_dex_super_nyquist_wings": np.full((n_obs, 2, 8), 0.04, dtype=np.float32),
        "baseline_radial_dex_core": np.full((n_obs, 2, 8), 0.10, dtype=np.float32),
        "baseline_radial_dex_super_nyquist_wings": np.full((n_obs, 2, 8), 0.15, dtype=np.float32),
        "model_mtf_rel_error": np.full((n_obs, 2, 8), 0.05, dtype=np.float32),
        "baseline_mtf_rel_error": np.full((n_obs, 2, 8), 0.18, dtype=np.float32),
    }
    turb_sum = {
        "exposure_duration_s": 10.0,
        "total_frames_per_observation": 5000,
        "model": {"psf_head": "unified_otf"},
    }

    # 1a. OTF-head mode with finite wind speeds (2x2 + 1 colorbar = 5 axes)
    otf_turb_npz = {
        **base_turb_npz,
        "polychromatic_filter_names": np.asarray(["IRCS_J", "IRCS_H", "IRCS_Kp"]),
        "polychromatic_strehl_abs_error": np.full((n_obs, 3), 0.015, dtype=np.float32),
        "baseline_polychromatic_filter_names": np.asarray(["IRCS_J", "IRCS_H", "IRCS_Kp"]),
        "baseline_polychromatic_strehl_abs_error": np.full((n_obs, 3), 0.09, dtype=np.float32),
    }
    fig_otf = render_turbulence_eval_figure(turb_sum, otf_turb_npz)
    try:
        assert len(fig_otf.axes) == 5
        txt_otf = _collect_strings(fig_otf)
        for tok in ("Max wind speed (m/s)", "On-axis IRCS |dStrehl|", "Mean-PSF IRCS_H", "HO open-loop OPD RMS (nm"):
            assert tok in txt_otf
    finally:
        plt.close(fig_otf)

    # 1b. pixel_softmax mode (no polychromatic) with all-NaN wind speeds (2x2, no colorbar = 4 axes)
    pix_turb_npz = {
        **base_turb_npz,
        "max_wind_mps": np.full((n_obs,), np.nan, dtype=np.float32),
    }
    fig_pix = render_turbulence_eval_figure({**turb_sum, "model": {"psf_head": "pixel_softmax"}}, pix_turb_npz)
    try:
        assert len(fig_pix.axes) == 4
        txt_pix = _collect_strings(fig_pix)
        assert "Zero-phase baseline (sigma_phi,true)" in txt_pix
        assert "Max wind speed (m/s)" not in txt_pix
    finally:
        plt.close(fig_pix)

    # 1c. Validation + exception leak safety
    with pytest.raises(ValueError, match="dpi"):
        render_turbulence_eval_figure(turb_sum, otf_turb_npz, dpi=24)
    with pytest.raises(ValueError, match="target_ho_openloop_rms_nm"):
        render_turbulence_eval_figure(turb_sum, {"model_hellinger": base_turb_npz["model_hellinger"]})

    def _boom(_self: object, *_a: object, **_k: object) -> None:
        raise RuntimeError("simulated turbulence suptitle error")

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(Figure, "suptitle", _boom)
        with pytest.raises(RuntimeError, match="simulated turbulence suptitle error"):
            render_turbulence_eval_figure(turb_sum, otf_turb_npz)
    assert list(plt.get_fignums()) == fignums_before

    # 2. Standalone PNG + Type-42 PDF export in run_psfr_eval WITHOUT --tb-logdir and WITH tensorboard blocked!
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is required for standalone export test")

    pupil_f64 = np.zeros((256, 256), dtype=np.float64)
    pupil_f64[0:16, 0:16] = 1.0
    obs_10s = tmp_path / "obs_notb_10s"
    obs_02s = tmp_path / "obs_notb_02s"
    for idx in range(4):
        _write_synthetic_specula_obs_tree(
            obs_10s / "reference" / f"obs_{idx:06d}",
            pupil_f64,
            run_id=f"notb10_run_{idx}",
            campaign="reference_profile",
            profile_ids=["good"],
            observation_index=idx,
            zenith_angle_deg=10.0 * idx,
            wind_speed_scale=1.0,
            wind_speed_m_s=[8.0 + 3.0 * idx, 12.0 + 3.0 * idx],
            num_windows=1,
            t_steps=2,
            modes=702,
            n_fields=8,
            seed=9910 + idx,
            include_long_exposures=True,
        )
    _write_synthetic_specula_obs_tree(
        obs_02s / "reference" / "obs_000000",
        pupil_f64,
        run_id="notb02_run_0",
        campaign="reference_profile",
        profile_ids=["good"],
        observation_index=0,
        zenith_angle_deg=0.0,
        wind_speed_scale=1.0,
        wind_speed_m_s=[10.0],
        num_windows=1,
        t_steps=2,
        modes=702,
        n_fields=8,
        seed=9950,
        include_long_exposures=False,
    )

    idx_10s = tmp_path / "idx_notb_10s"
    idx_02s = tmp_path / "idx_notb_02s"
    assert cli_main(["psfr", "index", str(obs_10s), "--output-dir", str(idx_10s)]) == 0
    assert cli_main(["psfr", "index", str(obs_02s), "--output-dir", str(idx_02s)]) == 0

    import csv

    def _split_manifest(idx_d: Path, train_ids: set[str], eval_ids: set[str]) -> tuple[Path, Path]:
        rows: list[dict[str, str]] = []
        cols: list[str] = []
        for sp in ("train.csv", "val.csv", "test.csv"):
            p = idx_d / sp
            if p.is_file():
                with p.open(newline="", encoding="utf-8") as fh:
                    rd = csv.DictReader(fh)
                    if not cols and rd.fieldnames:
                        cols = list(rd.fieldnames)
                    rows.extend(list(rd))
        tr_p = idx_d / "disjoint_train.csv"
        ev_p = idx_d / "disjoint_eval.csv"
        for dest, keep in ((tr_p, train_ids), (ev_p, eval_ids)):
            with dest.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=cols)
                wr.writeheader()
                wr.writerows([r for r in rows if r["run_id"] in keep])
        return tr_p, ev_p

    train_10s, eval_10s = _split_manifest(
        idx_10s, {"notb10_run_0"}, {"notb10_run_1", "notb10_run_2", "notb10_run_3"}
    )
    _, eval_02s = _split_manifest(idx_02s, set(), {"notb02_run_0"})
    ckpt = tmp_path / "notb_unified.pt"
    run_psfr_train(
        SimpleNamespace(
            manifest=train_10s,
            val_manifest=None,
            checkpoint=ckpt,
            no_probes=True,
            psf_head="unified_otf",
            coherent_fourier_max_cycles=16,
            uncert_polar_rings=5,
            dim=16,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=1,
            frame_chunk=2,
            grad_accum=1,
            max_steps=2,
            device="cpu",
            seed=97,
        )
    )

    rc_pdf_before = matplotlib.rcParams["pdf.fonttype"]
    out_10s = tmp_path / "out_notb_10s"
    out_02s = tmp_path / "out_notb_02s"
    with monkeypatch.context() as mp_no_tb:
        mp_no_tb.setitem(sys.modules, "tensorboard", None)
        _ = run_psfr_eval(
            SimpleNamespace(
                manifest=eval_10s,
                checkpoint=ckpt,
                output_dir=out_10s,
                train_manifest=train_10s,
                tb_logdir=None,
                require_long_exposures=True,
                query_chunk=8,
                frame_chunk=2,
                device="cpu",
            )
        )
        _ = run_psfr_eval(
            SimpleNamespace(
                manifest=eval_02s,
                checkpoint=ckpt,
                output_dir=out_02s,
                train_manifest=None,
                tb_logdir=None,
                query_chunk=8,
                frame_chunk=2,
                device="cpu",
            )
        )

    assert matplotlib.rcParams["pdf.fonttype"] == rc_pdf_before
    assert list(plt.get_fignums()) == fignums_before

    # All 4 10s PNG + Type-42 PDF pairs exist and have valid headers (Type-42 embeds CIDFontType2/FontFile2, never Type3)
    for stem in (
        "widefield_wing_and_mtf_10s",
        "turbulence_10s",
        "probe_10s_phase_psf_mtf",
        "polychromatic_ircs_10s",
    ):
        png_p = out_10s / f"{stem}.png"
        pdf_p = out_10s / f"{stem}.pdf"
        assert png_p.is_file() and png_p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        pdf_bytes = pdf_p.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 500
        assert b"/FontFile2" in pdf_bytes and b"/CIDFontType2" in pdf_bytes and b"/Type3" not in pdf_bytes

    # 0.2s-only fixture must write ZERO standalone .png or .pdf files
    assert list(out_02s.glob("*.png")) == []
    assert list(out_02s.glob("*.pdf")) == []


def test_psfr_compare_eval_alignment_paired_deltas_modes_figures_and_validation(tmp_path: Path) -> None:
    """Task 4.1: Cross-ablation psfr compare-eval alignment, paired Delta M cancellation, modes, figures, and validation."""
    import json
    from types import SimpleNamespace
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np
    from ultimate_project.evaluation.psfr_eval import (
        analytical_pixel_scale_mas,
        build_stamp_grid_geometry,
        run_psfr_compare_eval,
    )
    from ultimate_project.optics import (
        IRCS_20MAS_PIXEL_SCALE_MAS,
        SUBARU_DIAMETER_M,
        ircs_h_filter,
        ircs_j_filter,
        ircs_kp_filter,
    )
    from ultimate_project.training.psfr_telemetry import (
        _render_compare_polychromatic_figure,
        _render_compare_turbulence_figure,
        _render_compare_widefield_figure,
    )

    fignums_before = list(plt.get_fignums())

    geom_wf = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    n_rad = int(geom_wf.radial_centers_lam_d.shape[0])
    n_mtf = int(geom_wf.mtf_centers_u_norm.shape[0])
    assert n_rad == 47

    filters = [ircs_j_filter(), ircs_h_filter(), ircs_kp_filter()]
    geoms_ircs = []
    u_cuts = []
    for flt in filters:
        u_cut = float(flt.effective_wavelength_nm / float(flt.wavelengths_nm.min().item()))
        u_cuts.append(u_cut)
        lam_over_d_mas = 2.0 * analytical_pixel_scale_mas(
            float(flt.effective_wavelength_nm),
            diameter_m=SUBARU_DIAMETER_M,
            pupil_diameter_px=256,
            fft_size=512,
        )
        geoms_ircs.append(
            build_stamp_grid_geometry(
                128,
                pupil_diameter_px=256,
                fft_size=512,
                patch_grid=32,
                scale_lam_d_per_px=IRCS_20MAS_PIXEL_SCALE_MAS / lam_over_d_mas,
                mtf_cutoff_u_norm=u_cut,
            )
        )
    max_r_b = max(int(g.radial_centers_lam_d.shape[0]) for g in geoms_ircs)
    max_m_b = max(int(g.mtf_centers_u_norm.shape[0]) for g in geoms_ircs)

    n_obs = 9
    canon_rids = [f"obs_{i:03d}" for i in range(n_obs)]
    ho_true = np.asarray([110.0, 130.0, 155.0, 200.0, 235.0, 270.0, 325.0, 370.0, 420.0], dtype=np.float64)
    ph_true = np.asarray([0.24, 0.28, 0.33, 0.41, 0.48, 0.54, 0.63, 0.71, 0.80], dtype=np.float64)
    wind_true = np.asarray([7.0, 14.0, 21.0, 8.0, 15.0, 22.0, 9.0, 16.0, 24.0], dtype=np.float64)
    # Strong shared observation-level difficulty offset b(obs) across observations (must cancel identically in Delta M!)
    b_obs = np.asarray([0.000, 0.055, 0.110, 0.010, 0.065, 0.125, 0.020, 0.080, 0.140], dtype=np.float64)
    assert float(np.std(b_obs)) > 0.04

    def _write_eval_dir(
        dest: Path,
        *,
        psf_head: str,
        perm: list[int],
        metric_shift: float,
        include_poly: bool,
        include_baseline: bool = True,
        rids_override: list[str] | None = None,
        write_metrics_10s: bool = True,
    ) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        p_idx = np.asarray(perm, dtype=np.int64)
        rids = rids_override if rids_override is not None else [canon_rids[i] for i in perm]
        sum_payload = {
            "optical_geometry": {
                "stamp": 128,
                "pupil_diameter_px": 256,
                "fft_size": 512,
                "patch_grid": 32,
                "core_radius_lam_d": 2.44,
                "ao_nyquist_radius_lam_d": 16.0,
                "diameter_m": SUBARU_DIAMETER_M,
            },
            "long_exposure_10s": {
                "num_observations": len(rids),
                "optical_geometry": {
                    "stamp": 128,
                    "pupil_diameter_px": 256,
                    "fft_size": 512,
                    "patch_grid": 32,
                    "core_radius_lam_d": 2.44,
                    "ao_nyquist_radius_lam_d": 16.0,
                    "diameter_m": SUBARU_DIAMETER_M,
                },
                "model": {"psf_head": psf_head},
            },
        }
        (dest / "summary.json").write_text(json.dumps(sum_payload, indent=2), encoding="utf-8")
        if not write_metrics_10s:
            return dest

        m_hell = (0.040 + metric_shift + b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
        m_wing = (0.050 + metric_shift + 0.8 * b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
        m_mtf = (0.060 + metric_shift + 0.6 * b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
        m_str = (0.030 + metric_shift + 0.5 * b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
        m_ee50 = np.full((len(rids), 2, 4), 12.0, dtype=np.float64)
        m_ee50[0, :, :] = np.nan  # Deliberate NaN to verify RFC 8259 sanitization!

        dex_obs = np.full((len(rids), 2, 5, n_rad), 0.04 + metric_shift, dtype=np.float64)
        mtf_err_obs = np.where(geom_wf.mtf_passband_mask, 0.05 + metric_shift, 1.0e6)
        mtf_err_obs = np.broadcast_to(mtf_err_obs, (len(rids), 2, 5, n_mtf)).copy()
        mtf_true = np.where(geom_wf.mtf_passband_mask, 0.50, 1.0e6)
        mtf_true = np.broadcast_to(mtf_true, (2, 5, n_mtf)).copy()

        npz_d: dict[str, np.ndarray] = {
            "run_ids": np.asarray(rids),
            "target_ho_openloop_rms_nm": ho_true[p_idx].astype(np.float64),
            "target_phase_rms_rad": ph_true[p_idx].astype(np.float64),
            "max_wind_mps": wind_true[p_idx].astype(np.float64),
            "bands_nm": np.asarray([1250.0, 2200.0], dtype=np.float64),
            "radial_bin_centers_lam_d": geom_wf.radial_centers_lam_d.astype(np.float64),
            "radial_bin_counts": geom_wf.radial_bin_counts.astype(np.int64),
            "mtf_bin_centers_u_norm": geom_wf.mtf_centers_u_norm.astype(np.float64),
            "mtf_bin_counts": geom_wf.mtf_bin_counts.astype(np.int64),
            "mtf_passband_mask": geom_wf.mtf_passband_mask.astype(bool),
            "model_hellinger": m_hell,
            "model_radial_dex_super_nyquist_wings": m_wing,
            "model_mtf_rel_error": m_mtf,
            "model_strehl_abs_error": m_str,
            "model_ee50_abs_error_mas": m_ee50,
            "model_radial_dex_by_band_zone": np.mean(dex_obs, axis=0),
            "model_radial_dex_by_obs_band_zone": dex_obs,
            "model_mtf_true_radial_by_band_zone": mtf_true,
            "model_mtf_rel_error_curve_by_band_zone": np.mean(mtf_err_obs, axis=0),
            "model_mtf_rel_error_curve_by_obs_band_zone": mtf_err_obs,
        }
        if include_baseline:
            npz_d["baseline_hellinger"] = (0.35 + b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
            npz_d["baseline_radial_dex_super_nyquist_wings"] = (0.45 + 0.8 * b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
            npz_d["baseline_mtf_rel_error"] = (0.50 + 0.6 * b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
            npz_d["baseline_strehl_abs_error"] = (0.30 + 0.5 * b_obs[p_idx])[:, None, None] * np.ones((1, 2, 4), dtype=np.float64)
            npz_d["baseline_radial_dex_by_band_zone"] = np.full((2, 5, n_rad), 0.30, dtype=np.float64)
            npz_d["baseline_mtf_rel_error_curve_by_band_zone"] = np.broadcast_to(
                np.where(geom_wf.mtf_passband_mask, 0.35, 1.0e6), (2, 5, n_mtf)
            ).copy()

        if include_poly:
            n_f = len(filters)
            r_cen = np.full((n_f, max_r_b), np.nan, dtype=np.float64)
            r_cnt = np.full((n_f, max_r_b), np.nan, dtype=np.float64)
            r_dex_obs = np.full((len(rids), n_f, max_r_b), np.nan, dtype=np.float64)
            m_cen = np.full((n_f, max_m_b), np.nan, dtype=np.float64)
            m_cnt = np.full((n_f, max_m_b), np.nan, dtype=np.float64)
            m_pb = np.zeros((n_f, max_m_b), dtype=bool)
            m_t = np.full((n_f, max_m_b), np.nan, dtype=np.float64)
            m_e_obs = np.full((len(rids), n_f, max_m_b), np.nan, dtype=np.float64)
            b_r_d = np.full((n_f, max_r_b), np.nan, dtype=np.float64)
            b_m_e = np.full((n_f, max_m_b), np.nan, dtype=np.float64)

            for fi, g in enumerate(geoms_ircs):
                rb = int(g.radial_centers_lam_d.shape[0])
                mb = int(g.mtf_centers_u_norm.shape[0])
                r_cen[fi, :rb] = g.radial_centers_lam_d
                r_cnt[fi, :rb] = g.radial_bin_counts
                r_dex_obs[:, fi, :rb] = 0.03 + 0.01 * fi + metric_shift
                b_r_d[fi, :rb] = 0.25 + 0.02 * fi
                m_cen[fi, :mb] = g.mtf_centers_u_norm
                m_cnt[fi, :mb] = g.mtf_bin_counts
                m_pb[fi, :mb] = g.mtf_passband_mask
                m_t[fi, :mb] = np.where(g.mtf_passband_mask, 0.55, 1.0e6)
                m_e_obs[:, fi, :mb] = np.where(g.mtf_passband_mask, 0.06 + metric_shift, 1.0e6)
                b_m_e[fi, :mb] = np.where(g.mtf_passband_mask, 0.32, 1.0e6)

            npz_d.update(
                {
                    "polychromatic_filter_names": np.asarray([f.name for f in filters]),
                    "polychromatic_effective_wavelength_nm": np.asarray([f.effective_wavelength_nm for f in filters], dtype=np.float64),
                    "polychromatic_pixel_scale_mas": np.asarray([IRCS_20MAS_PIXEL_SCALE_MAS] * n_f, dtype=np.float64),
                    "polychromatic_radial_bin_centers_lam_d_by_filter": r_cen,
                    "polychromatic_radial_bin_counts_by_filter": r_cnt,
                    "polychromatic_radial_dex_by_filter": np.mean(r_dex_obs, axis=0),
                    "polychromatic_radial_dex_by_obs_filter": r_dex_obs,
                    "polychromatic_mtf_bin_centers_u_norm_by_filter": m_cen,
                    "polychromatic_mtf_bin_counts_by_filter": m_cnt,
                    "polychromatic_mtf_passband_mask_by_filter": m_pb,
                    "polychromatic_mtf_cutoff_u_norm": np.asarray(u_cuts, dtype=np.float64),
                    "polychromatic_mtf_true_radial_by_filter": m_t,
                    "polychromatic_mtf_rel_error_curve_by_filter": np.mean(m_e_obs, axis=0),
                    "polychromatic_mtf_rel_error_curve_by_obs_filter": m_e_obs,
                }
            )
            if include_baseline:
                npz_d.update(
                    {
                        "baseline_polychromatic_filter_names": np.asarray([f.name for f in filters]),
                        "baseline_polychromatic_radial_bin_centers_lam_d_by_filter": r_cen,
                        "baseline_polychromatic_radial_dex_by_filter": b_r_d,
                        "baseline_polychromatic_mtf_bin_centers_u_norm_by_filter": m_cen,
                        "baseline_polychromatic_mtf_rel_error_curve_by_filter": b_m_e,
                    }
                )

        np.savez_compressed(dest / "metrics_10s.npz", **npz_d)
        return dest

    # Create 3 valid directories with deliberately permuted run_id orders (1 pixel_softmax + 2 OTF heads)
    d_pix = _write_eval_dir(tmp_path / "eval_pixel", psf_head="pixel_softmax", perm=list(range(n_obs)), metric_shift=0.0, include_poly=False)
    d_veran = _write_eval_dir(tmp_path / "eval_veran", psf_head="veran_otf", perm=list(reversed(range(n_obs))), metric_shift=-0.010, include_poly=True)
    d_uni = _write_eval_dir(tmp_path / "eval_unified", psf_head="unified_otf", perm=[4, 0, 7, 2, 8, 1, 5, 3, 6], metric_shift=-0.020, include_poly=True)

    # Create invalid directories: missing metrics_10s.npz, mismatched run_ids, and baseline-less pair
    d_missing = _write_eval_dir(tmp_path / "eval_missing", psf_head="pixel_softmax", perm=list(range(n_obs)), metric_shift=0.0, include_poly=False, write_metrics_10s=False)
    d_mismatch = _write_eval_dir(
        tmp_path / "eval_mismatch",
        psf_head="pixel_softmax",
        perm=list(range(n_obs)),
        metric_shift=0.0,
        include_poly=False,
        rids_override=[f"other_{i:03d}" for i in range(n_obs)],
    )
    d_nobase_a = _write_eval_dir(tmp_path / "eval_nobase_a", psf_head="pixel_softmax", perm=list(range(n_obs)), metric_shift=0.0, include_poly=False, include_baseline=False)
    d_nobase_b = _write_eval_dir(tmp_path / "eval_nobase_b", psf_head="pixel_softmax", perm=list(reversed(range(n_obs))), metric_shift=-0.005, include_poly=False, include_baseline=False)

    # 1. Fail-fast ValueError BEFORE writing any file or rendering figures
    out_err = tmp_path / "out_should_not_exist"
    with pytest.raises(ValueError, match="metrics_10s.npz"):
        run_psfr_compare_eval(SimpleNamespace(eval_dirs=[d_pix, d_missing], output_dir=out_err))
    assert not out_err.exists()
    with pytest.raises(ValueError, match="Mismatched run_ids"):
        run_psfr_compare_eval(SimpleNamespace(eval_dirs=[d_pix, d_mismatch], output_dir=out_err))
    assert not out_err.exists()
    with pytest.raises(ValueError, match="baseline"):
        run_psfr_compare_eval(SimpleNamespace(eval_dirs=[d_nobase_a, d_nobase_b], output_dir=out_err, ref="mean-psf"))
    assert not out_err.exists()
    assert list(plt.get_fignums()) == fignums_before

    # 2. Default run (--x-axis ho_openloop, --ref default 0 = Pixel, --show-mean-psf=False)
    out_def = tmp_path / "out_compare_default"
    comp_def = run_psfr_compare_eval(
        SimpleNamespace(
            eval_dirs=[d_pix, d_veran, d_uni],
            output_dir=out_def,
            labels=["Pixel", "Veran", "Unified"],
            ref=None,
            x_axis="ho_openloop",
            show_mean_psf=False,
            dpi=120,
        )
    )
    assert list(plt.get_fignums()) == fignums_before

    # Strict RFC 8259 JSON check (zero NaN/Infinity tokens)
    raw_json = (out_def / "comparison_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    parsed_json = json.loads(
        raw_json,
        parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f"Illegal JSON constant {c}")),
    )
    assert parsed_json["run_ids"] == canon_rids
    assert parsed_json["reference"] == {"kind": "model", "index": 0, "label": "Pixel"}
    assert parsed_json["overall"]["rankings"]["hellinger"] == ["Unified", "Veran", "Pixel"]

    # Self-reference Delta M == 0.0 (atol=0) and exact shared-offset b(obs) cancellation (atol=1e-12)!
    per_h_del = parsed_json["per_observation"]["metrics"]["hellinger"]["delta_vs_ref"]
    assert all(v == 0.0 for v in per_h_del["Pixel"])
    np.testing.assert_allclose(per_h_del["Veran"], np.full(n_obs, -0.010), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(per_h_del["Unified"], np.full(n_obs, -0.020), rtol=0.0, atol=1e-12)

    ov_h = parsed_json["overall"]["metrics"]["hellinger"]["models"]
    assert ov_h["Pixel"]["delta_vs_ref_mean"] == 0.0 and ov_h["Pixel"]["delta_vs_ref_std"] == 0.0
    assert ov_h["Unified"]["std"] > 0.04  # Large inter-observation variance from b(obs)
    assert ov_h["Unified"]["delta_vs_ref_std"] == pytest.approx(0.0, abs=1e-12)  # Identical cancellation!
    assert ov_h["Unified"]["delta_vs_ref_mean"] == pytest.approx(-0.020, abs=1e-12)
    for reg_name in ("weak", "moderate", "strong"):
        reg_h = parsed_json["by_turbulence_regime"][reg_name]["metrics"]["hellinger"]["models"]
        assert reg_h["Unified"]["std"] > 0.03
        assert reg_h["Unified"]["delta_vs_ref_std"] == pytest.approx(0.0, abs=1e-12)
        assert reg_h["Unified"]["delta_vs_ref_mean"] == pytest.approx(-0.020, abs=1e-12)
        assert parsed_json["by_turbulence_regime"][reg_name]["rankings"]["hellinger"] == ["Unified", "Veran", "Pixel"]

    # All 3 PNG + Type-42 PDF pairs created (because 2 OTF directories have polychromatic data)
    for stem in ("compare_turbulence_10s", "compare_widefield_wing_and_mtf_10s", "compare_polychromatic_ircs_10s"):
        png_p = out_def / f"{stem}.png"
        pdf_p = out_def / f"{stem}.pdf"
        assert png_p.is_file() and png_p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        pdf_b = pdf_p.read_bytes()
        assert pdf_b.startswith(b"%PDF-") and b"/FontFile2" in pdf_b and b"/CIDFontType2" in pdf_b and b"/Type3" not in pdf_b

    # 3. Secondary mode: --x-axis residual_phase + --ref mean-psf + --show-mean-psf
    out_ph = tmp_path / "out_compare_phase_meanpsf"
    comp_ph = run_psfr_compare_eval(
        SimpleNamespace(
            eval_dirs=[d_pix, d_veran, d_uni],
            output_dir=out_ph,
            labels=["Pixel", "Veran", "Unified"],
            ref="mean-psf",
            x_axis="residual_phase",
            show_mean_psf=True,
            dpi=120,
        )
    )
    assert comp_ph["x_axis"] == "residual_phase"
    assert comp_ph["reference"]["kind"] == "mean_psf"
    assert comp_ph["overall"]["metrics"]["hellinger"]["baseline"]["delta_vs_ref_mean"] == 0.0
    assert comp_ph["overall"]["metrics"]["hellinger"]["models"]["Unified"]["delta_vs_ref_mean"] == pytest.approx(-0.33, abs=1e-12)
    assert comp_ph["overall"]["metrics"]["hellinger"]["models"]["Unified"]["delta_vs_ref_std"] == pytest.approx(0.0, abs=1e-12)

    # 4. Direct figure artist/limit verification: top-row zoom vs --show-mean-psf, unclipped 47-bin dex,
    # strict MTF passband spike suppression (max(y) < 2.0), and N_px/N_uv strip alignment!
    m_hell_mat = np.stack([0.04 + b_obs, 0.03 + b_obs, 0.02 + b_obs], axis=0)
    bundle_base = {
        "labels": ["Pixel", "Veran", "Unified"],
        "x_axis": "ho_openloop",
        "x_values": ho_true,
        "ref_kind": "model",
        "ref_idx": 0,
        "ref_label": "Pixel",
        "show_mean_psf": False,
        "optical_geometry": {"core_radius_lam_d": 2.44, "ao_nyquist_radius_lam_d": 16.0, "diameter_m": SUBARU_DIAMETER_M},
        "widefield_metrics": {
            k: {
                "models": m_hell_mat,
                "deltas": m_hell_mat - m_hell_mat[0:1],
                "baseline": 0.45 + b_obs,
            }
            for k in ("hellinger", "radial_dex_super_nyquist_wings", "mtf_rel_error", "strehl_abs_error")
        },
        "widefield_curves": {
            "r_lam_d": geom_wf.radial_centers_lam_d,
            "radial_bin_counts": geom_wf.radial_bin_counts,
            "u_norm": geom_wf.mtf_centers_u_norm,
            "mtf_bin_counts": geom_wf.mtf_bin_counts,
            "mtf_passband_mask": geom_wf.mtf_passband_mask,
            "bands_nm": np.asarray([1250.0, 2200.0]),
            "gt_mtf": np.broadcast_to(np.where(geom_wf.mtf_passband_mask, 0.5, 1.0e6), (2, n_mtf)),
            "model_dex": [np.full((2, n_rad), 0.04), np.full((2, n_rad), 0.03), np.full((2, n_rad), 0.02)],
            "model_mtf_err": [
                np.broadcast_to(np.where(geom_wf.mtf_passband_mask, 0.06, 1.0e6), (2, n_mtf)) for _ in range(3)
            ],
            "baseline_dex": np.full((2, n_rad), 0.30),
            "baseline_mtf_err": np.broadcast_to(np.where(geom_wf.mtf_passband_mask, 0.35, 1.0e6), (2, n_mtf)),
        },
        "polychromatic": {
            "model_indices": [1, 2],
            "model_labels": ["Veran", "Unified"],
            "filter_names": [f.name for f in filters],
            "u_cutoffs": u_cuts,
            "rad_centers": [g.radial_centers_lam_d for g in geoms_ircs],
            "rad_counts": [g.radial_bin_counts for g in geoms_ircs],
            "mtf_centers": [g.mtf_centers_u_norm for g in geoms_ircs],
            "mtf_counts": [g.mtf_bin_counts for g in geoms_ircs],
            "mtf_pb_masks": [g.mtf_passband_mask for g in geoms_ircs],
            "gt_mtf": [np.where(g.mtf_passband_mask, 0.55, 1.0e6) for g in geoms_ircs],
            "model_dex": [
                [np.full(g.radial_centers_lam_d.shape, 0.04) for g in geoms_ircs],
                [np.full(g.radial_centers_lam_d.shape, 0.02) for g in geoms_ircs],
            ],
            "model_mtf_err": [
                [np.where(g.mtf_passband_mask, 0.07, 1.0e6) for g in geoms_ircs],
                [np.where(g.mtf_passband_mask, 0.04, 1.0e6) for g in geoms_ircs],
            ],
            "baseline_dex": [np.full(g.radial_centers_lam_d.shape, 0.25) for g in geoms_ircs],
            "baseline_mtf_err": [np.where(g.mtf_passband_mask, 0.35, 1.0e6) for g in geoms_ircs],
        },
    }

    fig_t_zoom = _render_compare_turbulence_figure(bundle_base, dpi=100)
    fig_t_base = _render_compare_turbulence_figure({**bundle_base, "show_mean_psf": True}, dpi=100)
    try:
        assert len(fig_t_zoom.axes) == 8
        # Top-row y-max stays zoomed around trained models (<= 0.25) without --show-mean-psf,
        # and expands above 0.45 when --show-mean-psf overlays Mean-PSF!
        ax_top0 = fig_t_zoom.axes[0]
        ax_bot0 = fig_t_zoom.axes[4]
        assert ax_top0.get_ylim()[1] < 0.25
        assert fig_t_base.axes[0].get_ylim()[1] > 0.45
        # Verify tertile means are plotted as unconnected horizontally dodged markers with 95% bootstrap CIs
        # and 2 vertical tertile boundary dividers (no piecewise-linear connecting trend lines!)
        from matplotlib.container import ErrorbarContainer

        eb_top = [c for c in ax_top0.containers if isinstance(c, ErrorbarContainer)]
        eb_bot = [c for c in ax_bot0.containers if isinstance(c, ErrorbarContainer)]
        assert len(eb_top) == 3
        assert len(eb_bot) == 3
        for eb in eb_top + eb_bot:
            assert eb.lines[0].get_linestyle() == "None"
        x_m0 = np.asarray(eb_top[0].lines[0].get_xdata(), dtype=np.float64)
        x_m1 = np.asarray(eb_top[1].lines[0].get_xdata(), dtype=np.float64)
        x_m2 = np.asarray(eb_top[2].lines[0].get_xdata(), dtype=np.float64)
        assert np.all(x_m0 < x_m1) and np.all(x_m1 < x_m2)
        top_leg_texts = [t.get_text() for t in ax_top0.get_legend().get_texts()]
        assert any("Tertile boundaries" in s for s in top_leg_texts)
        assert "95% bootstrap CI" in fig_t_zoom._suptitle.get_text()  # type: ignore[attr-defined]
    finally:
        plt.close(fig_t_zoom)
        plt.close(fig_t_base)

    fig_wf_c = _render_compare_widefield_figure(bundle_base, dpi=100)
    fig_wf_base = _render_compare_widefield_figure({**bundle_base, "show_mean_psf": True}, dpi=100)
    try:
        assert len(fig_wf_c.axes) == 5
        ax_d, ax_m, ax_nr, ax_nm, ax_merr = fig_wf_c.axes
        assert ax_m.get_xlim() == pytest.approx((0.0, 1.03), abs=1e-6)
        wm_lo, wm_hi = ax_m.get_ylim()
        we_lo, we_hi = ax_merr.get_ylim()
        assert (-wm_lo) / (wm_hi - wm_lo) == pytest.approx((-we_lo) / (we_hi - we_lo), abs=1e-12)
        assert we_hi < 0.20
        assert fig_wf_base.axes[4].get_ylim()[1] > 0.45
        for ln in ax_d.get_lines():
            if len(ln.get_xdata()) > 2:
                assert len(ln.get_xdata()) == 47
        gt_lines = [ln for ln in ax_m.get_lines() if len(ln.get_xdata()) > 2]
        assert len(gt_lines) == 2
        for gln in gt_lines:
            assert float(gln.get_xdata()[-1]) == pytest.approx(1.0, abs=1e-12)
            assert float(gln.get_ydata()[-1]) == pytest.approx(0.0, abs=1e-12)
        for ln in ax_merr.get_lines():
            if len(ln.get_xdata()) > 2:
                assert float(np.max(ln.get_xdata())) <= 1.0 + 1e-6
                assert float(np.max(ln.get_ydata())) < 2.0
        np.testing.assert_allclose(
            [ln for ln in ax_nr.get_lines() if len(ln.get_xdata()) > 2][0].get_ydata(),
            geom_wf.radial_bin_counts,
            atol=0.0,
        )
        nm_step = [ln for ln in ax_nm.get_lines() if len(ln.get_xdata()) > 2][0]
        np.testing.assert_allclose(
            nm_step.get_xdata(),
            np.linspace(0.0, 1.0, int(geom_wf.mtf_passband_mask.sum()) + 1),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            nm_step.get_ydata()[:-1],
            geom_wf.mtf_bin_counts[geom_wf.mtf_passband_mask],
            atol=0.0,
        )
    finally:
        plt.close(fig_wf_c)
        plt.close(fig_wf_base)

    fig_poly_c = _render_compare_polychromatic_figure(bundle_base, dpi=100)
    fig_poly_base = _render_compare_polychromatic_figure({**bundle_base, "show_mean_psf": True}, dpi=100)
    try:
        assert len(fig_poly_c.axes) == 5
        ax_pd, ax_pm, ax_pnr, ax_pnm, ax_perr = fig_poly_c.axes
        assert ax_pm.get_xlim() == pytest.approx((0.0, 1.03), abs=1e-5)
        # Zero-aligned twin y-axes: y=0 sits at identical vertical fraction on left GT MTF and right |dMTF|/MTF axes,
        # and right axis auto-zooms tightly (< 0.20) around 0.04..0.07 model errors (expanding > 0.45 with --show-mean-psf)
        pm_lo, pm_hi = ax_pm.get_ylim()
        pe_lo, pe_hi = ax_perr.get_ylim()
        assert (-pm_lo) / (pm_hi - pm_lo) == pytest.approx((-pe_lo) / (pe_hi - pe_lo), abs=1e-12)
        assert pe_hi < 0.20
        assert fig_poly_base.axes[4].get_ylim()[1] > 0.45
        for ax_chk in (ax_pm, ax_perr):
            for ln in ax_chk.get_lines():
                if len(ln.get_xdata()) > 2:
                    assert float(np.max(ln.get_xdata())) <= 1.0 + 1e-6
                    assert float(np.max(ln.get_ydata())) < 2.0
        pnm_steps = [ln for ln in ax_pnm.get_lines() if len(ln.get_xdata()) > 2]
        assert len(pnm_steps) == 3
        for fi, g in enumerate(geoms_ircs):
            np.testing.assert_allclose(
                pnm_steps[fi].get_xdata(),
                np.linspace(0.0, 1.0, int(g.mtf_passband_mask.sum()) + 1),
                rtol=0.0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                pnm_steps[fi].get_ydata()[:-1],
                g.mtf_bin_counts[g.mtf_passband_mask],
                rtol=0.0,
                atol=0.0,
            )
        assert [len(ln.get_xdata()) for ln in ax_pnr.get_lines() if len(ln.get_xdata()) > 2] == [59, 45, 35]
        leg_poly = ax_perr.get_legend()
        assert leg_poly is not None
        leg_texts = [t.get_text() for t in leg_poly.get_texts()]
        assert any("u = D/lam_eff cutoff" in s for s in leg_texts)
        assert any("IRCS_J 1D Nyquist" in s and "0.79" in s for s in leg_texts)
        assert "u / (D / lam_eff)" in ax_pnm.get_xlabel()
    finally:
        plt.close(fig_poly_c)
        plt.close(fig_poly_base)

    # 5. pixel_softmax-only pair omits compare_polychromatic_ircs_10s cleanly
    out_pix_only = tmp_path / "out_compare_pix_only"
    comp_pix = run_psfr_compare_eval(
        SimpleNamespace(eval_dirs=[d_nobase_a, d_nobase_b], output_dir=out_pix_only, dpi=100)
    )
    assert comp_pix["polychromatic_on_axis"] is None
    assert (out_pix_only / "compare_turbulence_10s.png").is_file()
    assert (out_pix_only / "compare_widefield_wing_and_mtf_10s.png").is_file()
    assert not (out_pix_only / "compare_polychromatic_ircs_10s.png").exists()
    assert not (out_pix_only / "compare_polychromatic_ircs_10s.pdf").exists()
    assert list(plt.get_fignums()) == fignums_before






















