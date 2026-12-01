"""Attention visualization and encoder-to-decoder attention rollout utilities."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import torch


def plot_q2s_attention(
    attn_extractor: Any,
    query_pixel_idx: int,
    out_hw: tuple[int, int],
    nSubaps: int,
    show: bool = False,
):
    """Plot Query-to-Subaperture (Q2S) cross-attention maps for a specific output pixel."""
    del out_hw  # Retained in signature for caller compatibility.
    decoder_attns = [x for x in attn_extractor.saved_attentions if "decoder" in x["name"]]
    if not decoder_attns:
        return None

    # Shape: (B, num_heads, N_query, N_memory)
    last_layer_attn = decoder_attns[-1]["weights"][0]
    num_heads = int(last_layer_attn.shape[0])
    num_sub = int(nSubaps) * int(nSubaps)

    fig, axes = plt.subplots(1, num_heads, figsize=(4 * num_heads, 4))
    fig.suptitle(f"Cross-Attention Map for Phase Pixel {query_pixel_idx}", fontsize=14)

    for head in range(num_heads):
        attn_vec = last_layer_attn[head, query_pixel_idx, :num_sub]
        attn_grid = attn_vec.detach().cpu().reshape(nSubaps, nSubaps).numpy()

        ax = axes[head] if num_heads > 1 else axes
        im = ax.imshow(attn_grid, cmap="viridis", extent=[-1, 1, -1, 1])
        ax.set_title(f"Head {head}")
        ax.set_xlabel("x (Pupil normalized)")
        ax.set_ylabel("y (Pupil normalized)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, axes


def compute_attention_rollout(attn_extractor: Any, nSubaps: int) -> torch.Tensor | None:
    """Compute encoder-to-decoder attention rollout ``[N_queries, nSubaps * nSubaps]`` excluding registers."""
    encoder_attns = [
        x["weights"][0] for x in attn_extractor.saved_attentions if "encoder" in x["name"]
    ]
    decoder_attns = [
        x["weights"][0] for x in attn_extractor.saved_attentions if "decoder" in x["name"]
    ]
    if not encoder_attns or not decoder_attns:
        return None

    num_sub = int(nSubaps) * int(nSubaps)
    eye = torch.eye(num_sub, dtype=torch.float32)

    # 1. Rollout through encoder self-attention blocks (excluding register tokens).
    r_enc = eye.clone()
    for attn in encoder_attns:
        attn_mean = attn.detach().float().cpu().mean(dim=0)[:num_sub, :num_sub]
        attn_norm = 0.5 * eye + 0.5 * attn_mean
        attn_norm = attn_norm / attn_norm.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        r_enc = torch.matmul(attn_norm, r_enc)

    # 2. Bridge rollout to decoder queries using the final cross-attention block.
    cross_attn = decoder_attns[-1].detach().float().cpu().mean(dim=0)[:, :num_sub]
    cross_attn = cross_attn / cross_attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    r_total = torch.matmul(cross_attn, r_enc)
    r_total = r_total / r_total.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return r_total


__all__ = [
    "plot_q2s_attention",
    "compute_attention_rollout",
]
