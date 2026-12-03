"""Hybrid Muon + AdamW optimizer construction, parameter partitioning, and stepping."""

from __future__ import annotations

import torch
import torch.nn as nn

from ultimate_project.training.distributed import unwrap_model


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set the learning rate across all parameter groups of ``optimizer``."""
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """Return the learning rate of the first parameter group."""
    return float(optimizer.param_groups[0]["lr"])


def set_all_lrs(lr: float, *optimizers: torch.optim.Optimizer | None) -> None:
    """Set the learning rate across every non-None optimizer passed."""
    for opt in optimizers:
        if opt is not None:
            set_lr(opt, lr)


def zero_optimizers(*optimizers: torch.optim.Optimizer | None) -> None:
    """Zero gradients (``set_to_none=True``) across every non-None optimizer passed."""
    for opt in optimizers:
        if opt is not None:
            opt.zero_grad(set_to_none=True)


def split_muon_adamw_params(
    model: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[str], list[str]]:
    """Partition trainable parameters into 2D ``nn.Linear`` weights (Muon) and others (AdamW)."""
    base = unwrap_model(model)

    muon_params: list[torch.nn.Parameter] = []
    adamw_params: list[torch.nn.Parameter] = []
    muon_names: list[str] = []
    adamw_names: list[str] = []
    seen: set[int] = set()

    for module_name, module in base.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))

            full_name = f"{module_name}.{param_name}" if module_name else param_name
            use_muon = (
                isinstance(module, nn.Linear)
                and param_name == "weight"
                and param.ndim == 2
            )

            if use_muon:
                muon_params.append(param)
                muon_names.append(full_name)
            else:
                adamw_params.append(param)
                adamw_names.append(full_name)

    return muon_params, adamw_params, muon_names, adamw_names


def build_optimizers(
    model: torch.nn.Module,
    model_type: str,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
) -> tuple[torch.optim.Optimizer | None, torch.optim.Optimizer, list[str], list[str]]:
    """Build model-specific optimizers: ``AdamW`` for ``unet``, ``Muon+AdamW`` for ``vit``."""
    kind = model_type.lower()
    if kind == "unet":
        base = unwrap_model(model)
        adamw_params: list[torch.nn.Parameter] = []
        adamw_names: list[str] = []
        seen: set[int] = set()
        for name, param in base.named_parameters():
            if param.requires_grad and id(param) not in seen:
                seen.add(id(param))
                adamw_params.append(param)
                adamw_names.append(name)

        adamw_optimizer = torch.optim.AdamW(
            adamw_params,
            lr=lr,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )
        return None, adamw_optimizer, [], adamw_names

    if kind == "vit":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError(
                "This PyTorch build does not expose torch.optim.Muon. "
                "Install PyTorch 2.7+ (or a build with torch.optim.Muon) to train ViT."
            )

        muon_params, adamw_params, muon_names, adamw_names = split_muon_adamw_params(model)
        adamw_optimizer = torch.optim.AdamW(
            adamw_params,
            lr=lr,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )

        if not muon_params:
            return None, adamw_optimizer, [], adamw_names

        muon_optimizer = torch.optim.Muon(
            muon_params,
            lr=lr,
            weight_decay=weight_decay,
            adjust_lr_fn="match_rms_adamw",
        )
        return muon_optimizer, adamw_optimizer, muon_names, adamw_names

    raise ValueError(f"Unsupported model_type {model_type!r}; expected 'vit' or 'unet'.")


def build_hybrid_optimizers(
    model: torch.nn.Module,
    args: object,
) -> tuple[torch.optim.Optimizer | None, torch.optim.Optimizer, list[str], list[str]]:
    """Namespace wrapper around :func:`build_optimizers`."""
    explicit_type = getattr(args, "model", None)
    if explicit_type in ("vit", "unet"):
        model_type = explicit_type
    elif getattr(args, "unet", False):
        model_type = "unet"
    else:
        model_type = "vit"

    return build_optimizers(
        model=model,
        model_type=model_type,
        lr=float(getattr(args, "lr")),
        beta1=float(getattr(args, "beta1", 0.9)),
        beta2=float(getattr(args, "adamw_beta2", 0.999)),
        eps=float(getattr(args, "adamw_eps", 1e-8)),
        weight_decay=float(getattr(args, "weight_decay", 1e-4)),
    )


def step_optimizers(
    model: torch.nn.Module,
    muon_optimizer: torch.optim.Optimizer | None,
    adamw_optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None = None,
    clip_grad: float = 0.0,
) -> None:
    """Apply gradient unscaling/clipping, step active optimizers, and zero gradients."""
    scaler_enabled = scaler is not None and scaler.is_enabled()

    if scaler_enabled:
        assert scaler is not None
        if clip_grad > 0:
            if muon_optimizer is not None:
                scaler.unscale_(muon_optimizer)
            if adamw_optimizer is not None:
                scaler.unscale_(adamw_optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        if muon_optimizer is not None:
            scaler.step(muon_optimizer)
        if adamw_optimizer is not None:
            scaler.step(adamw_optimizer)
        scaler.update()
        zero_optimizers(muon_optimizer, adamw_optimizer)
        return

    if clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
    if muon_optimizer is not None:
        muon_optimizer.step()
    if adamw_optimizer is not None:
        adamw_optimizer.step()
    zero_optimizers(muon_optimizer, adamw_optimizer)


step_hybrid_optimizers = step_optimizers


def _collect_block_linear_weights(
    blocks: list[nn.Module],
) -> tuple[list[nn.Parameter], set[int]]:
    """Collect unique trainable 2D nn.Linear weight matrices inside transformer blocks."""
    matrices: list[nn.Parameter] = []
    matrix_ids: set[int] = set()
    for block in blocks:
        for layer in block.modules():
            if (
                isinstance(layer, nn.Linear)
                and layer.weight.requires_grad
                and layer.weight.ndim == 2
            ):
                pid = id(layer.weight)
                if pid not in matrix_ids:
                    matrix_ids.add(pid)
                    matrices.append(layer.weight)
    return matrices, matrix_ids


def partition_exposure_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split hidden 2D Linear weights in encoder, phase, and PSF blocks for Muon vs remaining for AdamW."""
    base = unwrap_model(model)
    blocks = (
        [block for _, block in base.encoder.attention_schedule()]
        + list(base.phase_decoder.blocks)
        + list(base.psf_decoder.blocks)
    )
    matrices, matrix_ids = _collect_block_linear_weights(blocks)
    remaining = [p for p in base.parameters() if p.requires_grad and id(p) not in matrix_ids]
    return matrices, remaining


def build_exposure_optimizers(
    model: nn.Module,
    *,
    lr: float = 2e-4,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.05,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Use Muon for hidden transformer block matrices and AdamW for the remaining exposure parameters."""
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "Exposure training requires PyTorch 2.7+ with torch.optim.Muon and match_rms_adamw"
        )
    matrices, remaining = partition_exposure_parameters(model)
    muon = torch.optim.Muon(
        matrices,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )
    adamw = torch.optim.AdamW(
        remaining,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
    )
    return muon, adamw


def partition_pretrainer_parameters(
    trainer: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split hidden 2D Linear weights in encoder and pretrainer cross blocks for Muon vs AdamW."""
    base = unwrap_model(trainer)
    blocks = (
        list(base.encoder.frame_blocks)
        + list(base.encoder.exchange_blocks)
        + [base.cross]
        + [head.cross for head in base.source_heads.values()]
    )
    matrices, matrix_ids = _collect_block_linear_weights(blocks)
    remaining = [p for p in base.parameters() if p.requires_grad and id(p) not in matrix_ids]
    return matrices, remaining


def build_pretrainer_optimizers(
    trainer: nn.Module,
    *,
    lr: float = 2e-4,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.05,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Use Muon for hidden transformer block matrices and AdamW for the remaining pretrainer parameters."""
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "Pretraining requires PyTorch 2.7+ with torch.optim.Muon and match_rms_adamw"
        )
    matrices, remaining = partition_pretrainer_parameters(trainer)
    muon = torch.optim.Muon(
        matrices,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )
    adamw = torch.optim.AdamW(
        remaining,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
    )
    return muon, adamw


__all__ = [
    "build_exposure_optimizers",
    "build_hybrid_optimizers",
    "build_optimizers",
    "build_pretrainer_optimizers",
    "get_lr",
    "partition_exposure_parameters",
    "partition_pretrainer_parameters",
    "set_all_lrs",
    "set_lr",
    "split_muon_adamw_params",
    "step_hybrid_optimizers",
    "step_optimizers",
    "zero_optimizers",
]
