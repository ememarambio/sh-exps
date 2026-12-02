"""Profile one SPECULA exposure per device. Run from the repository root with -m."""

import argparse
import json
import math
import statistics
import time
from contextlib import nullcontext

import torch

from dev import app


def partition_exposure_parameters(model):
    """Split hidden 2D Linear weights in encoder, phase, and PSF blocks for Muon vs remaining for AdamW."""
    blocks = (
        [block for _, block in model.encoder.attention_schedule()]
        + list(model.phase_decoder.blocks)
        + list(model.psf_decoder.blocks)
    )
    matrices = [
        layer.weight
        for block in blocks
        for layer in block.modules()
        if isinstance(layer, torch.nn.Linear) and layer.weight.requires_grad
    ]
    matrix_ids = {id(p) for p in matrices}
    remaining = [p for p in model.parameters() if p.requires_grad and id(p) not in matrix_ids]
    return matrices, remaining


def exposure_optimizers(model):
    """Use Muon for hidden transformer block matrices and AdamW for the remaining parameters."""
    matrices, remaining = partition_exposure_parameters(model)
    muon = torch.optim.Muon(matrices, lr=2e-4, momentum=0.95, weight_decay=0.05,
                            adjust_lr_fn="match_rms_adamw")
    adamw = torch.optim.AdamW(remaining, lr=2e-4, betas=(0.9, 0.95), weight_decay=0.05)
    return muon, adamw


def check_mps_bf16():
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch cannot access an MPS device in this process")
    # Some runtime versions disable unsupported autocast dtypes with a warning.
    with torch.autocast("mps", dtype=torch.bfloat16):
        sample = torch.ones(2, 2, device="mps")
        result = sample @ sample
    torch.mps.synchronize()
    if result.dtype != torch.bfloat16:
        raise RuntimeError(f"Expected bfloat16 from MPS autocast, received {result.dtype}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--encoder-pairs", type=int, help="Number of complete frame/cross-frame pairs")
    parser.add_argument("--encoder-attention", choices=("interleaved", "omega"), default="interleaved")
    parser.add_argument("--profile-frames", type=int,
                        help="Frames per accelerator exposure, 1 to 100 (CUDA default 100, MPS default 2)")
    parser.add_argument("--phase-depth", type=int)
    parser.add_argument("--psf-depth", type=int, help="Cross-attention blocks in the field PSF decoder")
    parser.add_argument("--frame-chunk", type=int)
    parser.add_argument("--steps", type=int, default=8, help="Measured optimizer updates after two warmups")
    parser.add_argument("--consistency", action="store_true", help="Also backpropagate through on-axis optics")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-smoke", action="store_true", help="Exercise the code with miniature CPU inputs")
    mode.add_argument("--cluster-profile", action="store_true", help="Use one CUDA GPU for full 100-frame exposures")
    mode.add_argument("--mps-bf16", action="store_true", help="Profile on Apple MPS using bfloat16 autocast")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.profile_frames is None:
        args.profile_frames = 100 if args.cluster_profile else 2
    if not 1 <= args.profile_frames <= 100:
        parser.error("--profile-frames must be between 1 and 100")
    if args.mps_bf16:
        try:
            check_mps_bf16()
        except (RuntimeError, TypeError) as exc:
            parser.error(f"--mps-bf16 requires working MPS bfloat16 autocast: {exc}")
        device = torch.device("mps")
        device_name = "Apple MPS"
        synchronize = torch.mps.synchronize
    elif args.cluster_profile:
        if not torch.cuda.is_available():
            parser.error("--cluster-profile requires an available CUDA GPU")
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name()
        synchronize = torch.cuda.synchronize
    else:
        device = torch.device("cpu")
        device_name = "CPU smoke check"
        synchronize = None
    torch.manual_seed(19)
    _, definitions = app.run()
    supervised_losses = definitions["supervised_losses"]
    geometry = dict(frame_size=28, patch_grid=4, modes=8, stamp=8, fft_size=64) if args.cpu_smoke else {}
    overrides = {k: v for k, v in vars(args).items()
                 if k in ("dim", "heads", "encoder_pairs", "phase_depth", "psf_depth", "frame_chunk") and v is not None}
    cfg = definitions["ExposureConfig"](**geometry, **overrides, encoder_attention=args.encoder_attention)
    t = 2 if args.cpu_smoke else args.profile_frames
    side = 8 * cfg.patch_grid
    pupil = torch.ones(side, side)
    pupil[0, 0] = 0
    model = definitions["PSFReconstructionTransformer"](pupil, cfg).to(device).train()
    optimizers = exposure_optimizers(model)
    use_bf16 = args.mps_bf16 or (args.cluster_profile and torch.cuda.is_bf16_supported())
    frames = torch.rand(1, t, cfg.frame_size, cfg.frame_size, device=device)
    commands = torch.randn(1, t, cfg.modes, device=device)
    xy = torch.rand(16, 2, device=device) * 20 - 10
    xy[0] = 0
    bands = xy.new_tensor([1250., 2200.]).repeat(16)
    queries = torch.cat((xy.repeat_interleave(2, dim=0), bands[:, None]), dim=-1)[None]
    phase = torch.zeros(1, t, side, side, device=device)
    stamp = torch.full((1, 32, cfg.stamp, cfg.stamp), 0.8 / cfg.stamp**2, device=device)
    seconds = []
    if args.cluster_profile:
        torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps + 2):
        if synchronize is not None:
            synchronize()
        start = time.perf_counter()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        backend = nullcontext()
        if args.cluster_profile:
            # A dense 104,000-token score matrix can exceed the memory of an entire GPU.
            from torch.nn.attention import SDPBackend, sdpa_kernel
            backend = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                                   SDPBackend.CUDNN_ATTENTION])
        with backend, torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            output = model(frames, commands, queries)
        loss = sum(supervised_losses(output, phase, stamp, model.pupil, phase_rms=1.0))
        if args.consistency:
            loss = loss + 0.1 * model.on_axis_consistency(output, queries)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for optimizer in optimizers:
            optimizer.step()
        if synchronize is not None:
            synchronize()
        if step >= 2:
            seconds.append(time.perf_counter() - start)
        last_loss = loss.detach().item()
        del output, loss
    if not math.isfinite(last_loss):
        raise ValueError("Nonfinite training loss")
    report = dict(device=device_name, torch=torch.__version__,
                  autocast="bf16" if use_bf16 else "fp32", dim=cfg.dim, heads=cfg.heads,
                  encoder_attention=cfg.encoder_attention,
                  encoder_pairs=cfg.encoder_pairs, phase_depth=cfg.phase_depth, psf_depth=cfg.psf_depth,
                  frames=t, queries=32,
                  frame_chunk=cfg.frame_chunk, consistency=args.consistency, steps=len(seconds),
                  optimizer="Muon + AdamW", parameters=sum(p.numel() for p in model.parameters()),
                  median_seconds=statistics.median(seconds),
                  last_loss=last_loss, last_grad_norm=norm.item())
    if args.encoder_attention == "omega":
        report["register_only_stages_one_based"] = [i + 1 for i in model.encoder.register_stages]
    if args.cluster_profile:
        report.update(peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                      device_gib=torch.cuda.get_device_properties(device).total_memory / 2**30)
    elif args.mps_bf16:
        report.update(end_tensor_allocated_gib=torch.mps.current_allocated_memory() / 2**30,
                      end_driver_allocated_gib=torch.mps.driver_allocated_memory() / 2**30)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
