# src/ultimate_project/metrics.py
import torch

@torch.no_grad()
def calculate_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    # Ensure mask is boolean and on same device as pred
    mask_bool = mask.to(device=pred.device).to(torch.bool)

    assert pred.shape[0] == 1, f"For now, batch size is exclusively 1. Got pred.shape[0]={pred.shape[0]}"
    B = pred.shape[0]
    # Support both (B, C, H, W) and (B, H, W) pred/target shapes
    if pred.dim() == 4:
        # expand mask (H, W) -> (B, H, W)
        mask_exp = mask_bool.unsqueeze(0).expand(B, -1, -1)
        pred_valid = pred[:, 0, :, :][mask_exp]
        target_valid = target[:, 0, :, :][mask_exp] if target.dim() == 4 else target[mask_exp]
    elif pred.dim() == 3:
        mask_exp = mask_bool.unsqueeze(0).expand(B, -1, -1)
        pred_valid = pred[mask_exp]
        target_valid = target[:, 0, :, :][mask_exp] if target.dim() == 4 else target[mask_exp]
    elif pred.dim() == 2:
        pred_valid = pred[mask_bool]
        target_valid = target[:, 0, :, :][mask_exp] if target.dim() == 4 else target[mask_exp]
    else:
        raise ValueError(f"Unsupported pred tensor shape: {pred.shape}")

    opl = pred_valid - target_valid
    delta_opl2 = torch.mean(torch.square(opl)) - torch.square(torch.mean(opl))
    return delta_opl2

@torch.no_grad()
def reduce_mean(value, distributed):
    if not distributed:
        return value
    value = value.clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    value /= dist.get_world_size()
    return value

@torch.no_grad()
def reduce_sum_count(value_sum, count, device, distributed):
    stats = torch.tensor(
        [float(value_sum), float(count)],
        device=device,
        dtype=torch.float64,
    )
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return stats[0].item(), int(stats[1].item())