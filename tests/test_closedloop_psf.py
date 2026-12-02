"""Unit and physics-invariant tests for the closed-loop PSF reconstruction transformer in dev.py."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import types
from functools import lru_cache
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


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
def load_dev_definitions() -> dict:
    """Load dev.py definitions with real marimo if installed, or a lightweight shim otherwise."""
    if importlib.util.find_spec("marimo") is not None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import dev

        _, defs = dev.app.run()
        return defs

    shim = types.ModuleType("marimo")

    class _MiniApp:
        def __init__(self, **kwargs):
            self._cells = []

        def cell(self, fn=None, **kwargs):
            if fn is None:
                return lambda f: self.cell(f, **kwargs)
            self._cells.append(fn)
            return fn

        def run(self):
            defs = {}
            outputs = []
            for fn in self._cells:
                sig = inspect.signature(fn)
                kwargs = {name: defs[name] for name in sig.parameters}
                result = fn(**kwargs)
                outputs.append(result)
                names = _extract_return_names(fn)
                if len(names) == 1:
                    val = result[0] if isinstance(result, tuple) and len(result) == 1 else result
                    defs[names[0]] = val
                elif len(names) > 1:
                    for name, val in zip(names, result, strict=True):
                        defs[name] = val
            return outputs, defs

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
        _, defs = module.app.run()
        return defs
    finally:
        if prev is None:
            sys.modules.pop("marimo", None)
        else:
            sys.modules["marimo"] = prev


def _available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _mini_config(defs: dict, **overrides):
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
    return defs["ExposureConfig"](**base)


@pytest.mark.parametrize("device", _available_devices())
def test_encoder_dark_subaperture_invariance_and_sparse_telemetry(device: str) -> None:
    defs = load_dev_definitions()
    torch.manual_seed(7)
    cfg = _mini_config(defs)
    pupil = torch.ones(32, 32)
    pupil[:8, :8] = 0.0  # completely dark top-left subaperture (0, 0)
    adapter = defs["TelemetryAdapter"](3, cfg.dim, target_scale=[2.0, 4.0, 8.0])
    model = defs["PSFReconstructionTransformer"](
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
    defs = load_dev_definitions()
    torch.manual_seed(11)
    cfg = _mini_config(defs, encoder_pairs=12, encoder_attention=mode, dim=16, heads=2)
    pupil = torch.ones(32, 32)
    adapter = defs["TelemetryAdapter"](2, cfg.dim)
    model = defs["PSFReconstructionTransformer"](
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
    aux = {"probe": (torch.randn(2, 2, 2) * 10.0, torch.tensor([[0.25, 1.75], [0.5, 2.5]]))}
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
    defs = load_dev_definitions()
    torch.manual_seed(23)
    cfg = _mini_config(defs, psf_depth=2, dim=16, heads=2)
    pupil = torch.ones(32, 32)
    model = defs["PSFReconstructionTransformer"](pupil, cfg).to(device).eval()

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

    active = defs["illuminated_subapertures"](model.query_pupil, cfg.patch_grid)
    patch_ids = active.expand(2, num_frames, -1)
    memory = defs["ExposureMemory"](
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
    permuted = defs["ExposureMemory"](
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
    swapped = defs["ExposureMemory"](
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
    weights = defs["psf_spatial_softmax"](logits)
    (grad,) = torch.autograd.grad(weights[0, 0], logits)
    ref = torch.softmax(logits.detach().cpu().double(), dim=-1)
    small = (ref[0, 0] * ref[0, 1]).float().to(device)
    torch.testing.assert_close(grad[0], torch.stack((small, -small)), atol=0.0, rtol=1e-5)
