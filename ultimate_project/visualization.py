# src/ultimate_project/visualization.py
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from ultimate_project.distributed import unwrap_model, make_batched_pupil
from ultimate_project.precision import autocast_context
from ultimate_project.metrics import calculate_mse


@torch.no_grad()
def log_validation_figure_from_batch(writer, model, pupil, batch, device, global_step, args):
    if batch is None:
        return
    frame, phase = batch
    fig, rmse = show_batch_training(
        model=model,
        inputs=frame,
        labels=phase,
        pupil=pupil,
        device=device,
        example_idx=0,
        global_step=global_step,
        args=args
    )
    writer.add_figure("val/dense_example", fig, global_step=global_step, close=True)
    writer.add_scalar("val/dense_rmse_subset", rmse, global_step)
    plt.close(fig)

def log_model_histograms(writer, model, global_step):
    model_to_log = unwrap_model(model)
    for name, param in model_to_log.named_parameters():
        writer.add_histogram(f"params/{name}", param.detach().float().cpu(), global_step)
        if param.grad is not None:
            writer.add_histogram(f"grads/{name}", param.grad.detach().float().cpu(), global_step)

@torch.no_grad()
def show_batch_training(
    model,
    inputs,
    labels,
    pupil,
    device,
    example_idx=0,
    fillvalue=0.0,
    global_step=0,
    args=None,
):
    """
    Run one dense validation-style inference and plot a single example.
    inputs:  B,1,H,W
    labels:  B,1,H,W
    pupil:   H,W
    """
    was_training = model.training
    model.eval()

    idx = min(example_idx, inputs.shape[0] - 1)

    # Slice on CPU first so only one sample is moved to GPU.
    inputs_1 = inputs[idx:idx+1].to(device, non_blocking=True)
    labels_1 = labels[idx:idx+1].to(device, non_blocking=True)

    H, W = labels_1.shape[-2], labels_1.shape[-1]
    pupil = pupil.to(device)
    pupil_1 = make_batched_pupil(pupil, 1)

    with autocast_context(device, args.precision):
        if args.unet:
            preds = model(inputs_1, pupil_1)
        elif args.densevit:
            preds = model(inputs_1)
        else:
            preds = model(inputs_1, pupil_1, H, W, fill_value=fillvalue,
                         return_sparse=False)

    if preds.ndim == 3:
        preds = preds.unsqueeze(1)

    if was_training:
        model.train()


    inp = inputs_1[0, 0].detach().float().cpu()
    gt = labels_1[0, 0].detach().float().cpu()
    pr = preds[0, 0].detach().float().cpu()
    pupil_cpu = pupil_1[0].detach().cpu().bool()

    inp_np = inp.numpy()
    gt_np = gt.numpy()
    pr_np = pr.numpy()
    mask_np = pupil_cpu.numpy()

    gt_masked = np.ma.masked_where(~mask_np, gt_np)
    pr_masked = np.ma.masked_where(~mask_np, pr_np)
    res_np = gt_np - pr_np
    res_masked = np.ma.masked_where(~mask_np, res_np)

    valid_gt = gt_np[mask_np]
    valid_pr = pr_np[mask_np]
    valid_res = res_np[mask_np]

    vmin = float(min(valid_gt.min(), valid_pr.min()))
    vmax = float(max(valid_gt.max(), valid_pr.max()))
    rmax = float(np.max(np.abs(valid_res)))
    rmse = torch.sqrt(calculate_mse(pr.unsqueeze(0), gt.unsqueeze(0), pupil_cpu))

    fig, axes = plt.subplots(1, 5, figsize=(18, 4.5),
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.06]})

    ax_in, ax_gt, ax_pr, ax_res, cax = axes

    im_in = ax_in.imshow(inp_np, cmap="gray")
    ax_in.set_title("SHWFS frame")

    im_gt = ax_gt.imshow(gt_np, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_gt.set_title("GT OPD")

    im_pr = ax_pr.imshow(pr_np, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_pr.set_title("Predicted OPD")

    im_res = ax_res.imshow(res_np, vmin=-rmax, vmax=rmax, cmap="RdBu_r")
    ax_res.set_title("Residual")
    ax_res.set_xlabel(f"RMSE = {rmse:.4f} microns")

    for ax in (ax_in, ax_gt, ax_pr, ax_res):
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    cbar = fig.colorbar(im_gt, cax=cax)
    cbar.set_label("OPD micron")
    if args.unet:
        name="unet"
    elif args.densevit:
        name="vit"
    else:
        raise NotImplementedError
    plt.savefig(Path(args.savefigpath)/f"{args.nsubaps}x{args.nsubaps}_{name}_{global_step}.png")

    return fig, rmse

def log_line(msg, pbar=None):
    if pbar is not None:
        pbar.write(msg)
    else:
        print(msg, flush=True)

def plot_q2s_attention(attn_extractor, query_pixel_idx, out_hw, nSubaps):
    """
    Plots the Query-to-Subaperture (Q2S) attention map for a specific output pixel coordinate.
    """
    # Grab the attention from the final decoder layer (usually the last entry in saved_attentions)
    decoder_attns = [x for x in attn_extractor.saved_attentions if "decoder" in x["name"]]
    if not decoder_attns:
        print("No decoder cross-attentions found.")
        return
    
    # Shape: (B, num_heads, N_query, N_memory)
    last_layer_attn = decoder_attns[-1]["weights"][0] # Take first batch item
    num_heads = last_layer_attn.shape[0]
    
    fig, axes = plt.subplots(1, num_heads, figsize=(4 * num_heads, 4))
    fig.suptitle(f"Cross-Attention Map for Phase Pixel {query_pixel_idx}", fontsize=14)
    
    for head in range(num_heads):
        # Extract row corresponding to our query pixel, discarding register dimensions if any
        # shape: (N_memory)
        attn_vec = last_layer_attn[head, query_pixel_idx, :nSubaps*nSubaps]
        attn_grid = attn_vec.reshape(nSubaps, nSubaps).numpy()
        
        ax = axes[head] if num_heads > 1 else axes
        im = ax.imshow(attn_grid, cmap='viridis', extent=[-1, 1, -1, 1])
        ax.set_title(f"Head {head}")
        ax.set_xlabel("x (Pupil normalized)")
        ax.set_ylabel("y (Pupil normalized)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.show()

def compute_attention_rollout(attn_extractor, nSubaps):
    """
    Computes end-to-end attention rollout combining encoder self-attentions and
    decoder cross-attention.
    """
    encoder_attns = [x["weights"][0] for x in attn_extractor.saved_attentions if "encoder" in x["name"]]
    decoder_attns = [x["weights"][0] for x in attn_extractor.saved_attentions if "decoder" in x["name"]]
    
    if not encoder_attns or not decoder_attns:
        return None
    
    num_sub = nSubaps * nSubaps
    
    # 1. Rollout through the encoder (ignoring register tokens)
    R_enc = torch.eye(num_sub)
    for attn in encoder_attns:
        # Mean across heads
        attn_mean = attn.mean(dim=0)[:num_sub, :num_sub]
        # Add residual connection identity and normalize
        I = torch.eye(num_sub)
        attn_norm = 0.5 * I + 0.5 * attn_mean
        attn_norm = attn_norm / attn_norm.sum(dim=-1, keepdim=True)
        R_enc = torch.matmul(attn_norm, R_enc)
        
    # 2. Bridge rollout to decoder queries using the final cross-attention block
    cross_attn = decoder_attns[-1].mean(dim=0)[:, :num_sub] # (N_queries, N_subaps)
    cross_attn = cross_attn / cross_attn.sum(dim=-1, keepdim=True)
    
    # Total mapping from output pixels (queries) directly to raw subapertures
    R_total = torch.matmul(cross_attn, R_enc)
    return R_total
