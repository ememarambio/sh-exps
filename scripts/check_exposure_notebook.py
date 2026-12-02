"""Run the saved science-model smoke check. Optionally trace both encoder schedules."""

import argparse
from dataclasses import fields, replace

import torch

from dev import app, smoke_check


def check_schedule(definitions, config):
    model = definitions["PSFReconstructionTransformer"](torch.ones(8, 8), config).eval()
    calls = []

    def record(block, inputs):
        calls.append(tuple(inputs[0].shape[:2]))

    hooks = [block.register_forward_pre_hook(record) for block in model.encoder.modules()
             if isinstance(block, definitions["ViT5Block"])]
    try:
        with torch.no_grad():
            memory = model.encode(torch.zeros(1, 3, 14, 14), torch.zeros(1, 3, 3))
    finally:
        for hook in hooks:
            hook.remove()

    # Four lit subapertures, two command tokens and four registers per frame.
    expected = []
    register_stages = {1: (), 3: (2,), 12: (2, 6, 10)}[config.encoder_pairs]
    for stage in range(1, config.encoder_pairs + 1):
        registers_only = config.encoder_attention == "omega" and stage in register_stages
        expected.extend([(3, 10), (1, 12 if registers_only else 30)])
    assert calls == expected, (config.encoder_attention, config.encoder_pairs, calls)
    assert memory.subapertures.shape == (1, 3, 4, 16)
    assert memory.commands.shape == (1, 3, 2, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-schedule", action="store_true",
                        help="Also run the full notebook and trace both encoders at 1, 3 and 12 pairs")
    args = parser.parse_args()
    if not args.attention_schedule:
        science, _ = smoke_check.run()
        assert science["both heads received gradients"]
        assert abs(science["pinhole stamp flux"] - 1 / 64) < 1e-7
        print("Saved science model passed on one three-frame CPU exposure.")
        return

    outputs, definitions = app.run()
    config = definitions["ExposureConfig"]()
    assert (config.encoder_pairs, config.dim, config.heads, config.phase_depth, config.psf_depth) == (12, 144, 6, 3, 1)
    assert {"spatial_depth", "temporal_depth", "pool_grid", "step_ns"}.isdisjoint(f.name for f in fields(config))
    science = definitions["exposure_check"]
    assert science["both heads received gradients"]
    assert abs(science["pinhole stamp flux"] - 1 / 64) < 1e-7
    for name in ("exposure_check", "interleaved_attention_check", "omega_attention_check", "wind_pretraining_check"):
        assert definitions[name] in outputs, f"{name} has no corresponding cell output"

    small = replace(config, frame_size=14, patch_grid=2, modes=3, command_tokens=2,
                    dim=16, heads=2, phase_depth=1, frame_chunk=3, stamp=4, fft_size=16)
    for mode in ("interleaved", "omega"):
        for pairs in (1, 3, 12):
            check_schedule(definitions, replace(small, encoder_attention=mode, encoder_pairs=pairs))
    print(f"Executed {len(outputs)} cells. Science and pretraining checks passed. "
          "Observed complete attention pairs at depths 1, 3 and 12 in both modes.")


if __name__ == "__main__":
    main()
