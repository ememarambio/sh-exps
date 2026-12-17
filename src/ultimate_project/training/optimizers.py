"""Hybrid Muon + AdamW optimizer construction, parameter partitioning, and stepping."""

from __future__ import annotations

from collections.abc import Iterable
import math

import torch
import torch.nn as nn

from ultimate_project.training.distributed import unwrap_model


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set the learning rate across all parameter groups of ``optimizer``, respecting ``lr_scale``."""
    base_lr = float(lr)
    for pg in optimizer.param_groups:
        pg["lr"] = base_lr * float(pg["lr_scale"]) if "lr_scale" in pg else base_lr


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """Return the unscaled base/decoder learning rate (falling back to group 0)."""
    for pg in optimizer.param_groups:
        if pg.get("role") == "decoder":
            return float(pg["lr"])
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


def _partition_psfr_parameters(
    base: nn.Module,
    blocks: list[nn.Module],
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split closed-loop trainable parameters into Muon 2D block weights, AdamW decay weights, and AdamW no-decay parameters."""
    muon_params, muon_ids = _collect_block_linear_weights(blocks)

    adamw_decay_params: list[nn.Parameter] = []
    decay_ids: set[int] = set()
    for module in base.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            weight = module.weight
            wid = id(weight)
            if weight.requires_grad and wid not in muon_ids and wid not in decay_ids:
                decay_ids.add(wid)
                adamw_decay_params.append(weight)

    adamw_no_decay_params: list[nn.Parameter] = []
    no_decay_ids: set[int] = set()
    for param in base.parameters():
        pid = id(param)
        if param.requires_grad and pid not in muon_ids and pid not in decay_ids and pid not in no_decay_ids:
            no_decay_ids.add(pid)
            adamw_no_decay_params.append(param)

    return muon_params, adamw_decay_params, adamw_no_decay_params


def partition_exposure_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split exposure model parameters into Muon block matrices, AdamW decay weights, and AdamW zero-decay parameters."""
    base = unwrap_model(model)
    phase_blocks = [] if base.phase_decoder is None else list(base.phase_decoder.blocks)
    blocks = (
        [block for _, block in base.encoder.attention_schedule()]
        + phase_blocks
        + list(base.psf_decoder.blocks)
    )
    return _partition_psfr_parameters(base, blocks)


def partition_exposure_encoder_decoder_parameters(
    model: nn.Module,
) -> dict[str, list[nn.Parameter]]:
    """Split exposure model parameters into encoder/decoder Muon, AdamW-decay, and AdamW-no-decay lists."""
    base = unwrap_model(model)
    muon_params, decay_params, no_decay_params = partition_exposure_parameters(base)
    encoder_ids = {id(p) for p in base.encoder.parameters() if p.requires_grad}
    return {
        "enc_muon": [p for p in muon_params if id(p) in encoder_ids],
        "dec_muon": [p for p in muon_params if id(p) not in encoder_ids],
        "enc_decay": [p for p in decay_params if id(p) in encoder_ids],
        "dec_decay": [p for p in decay_params if id(p) not in encoder_ids],
        "enc_no_decay": [p for p in no_decay_params if id(p) in encoder_ids],
        "dec_no_decay": [p for p in no_decay_params if id(p) not in encoder_ids],
    }


def clear_encoder_grads(model: nn.Module) -> None:
    """Clear ``.grad = None`` on ``model.encoder`` parameters while keeping ``requires_grad=True`` for DDP."""
    base = unwrap_model(model)
    for param in base.encoder.parameters():
        param.grad = None


def freeze_encoder_for_step(
    model: nn.Module,
    *_optimizers: torch.optim.Optimizer | None,
) -> None:
    """Clear encoder ``.grad = None`` before clipping and stepping so weights, moments, and WD stay untouched."""
    base = unwrap_model(model)
    for param in base.encoder.parameters():
        param.grad = None


def _validate_psfr_optimizer_moments(
    momentum: float,
    betas: tuple[float, float],
) -> tuple[float, tuple[float, float]]:
    if isinstance(momentum, bool) or not math.isfinite(float(momentum)) or not (0.0 < float(momentum) < 1.0):
        raise ValueError(f"muon momentum must be in (0, 1), got {momentum!r}")
    if len(betas) != 2:
        raise ValueError(f"betas must be a 2-tuple, got {betas!r}")
    b1, b2 = betas
    if isinstance(b1, bool) or not math.isfinite(float(b1)) or not (0.0 < float(b1) < 1.0):
        raise ValueError(f"beta1 must be in (0, 1), got {b1!r}")
    if isinstance(b2, bool) or not math.isfinite(float(b2)) or not (0.0 < float(b2) < 1.0):
        raise ValueError(f"beta2 must be in (0, 1), got {b2!r}")
    return float(momentum), (float(b1), float(b2))


def build_exposure_optimizers(
    model: nn.Module,
    *,
    lr: float = 2e-4,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.05,
    encoder_lr_scale: float = 1.0,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Use Muon for hidden transformer block matrices and AdamW (decay / no_decay) for remaining exposure parameters."""
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "Exposure training requires PyTorch 2.7+ with torch.optim.Muon and match_rms_adamw"
        )
    momentum, betas = _validate_psfr_optimizer_moments(momentum, betas)
    if (
        isinstance(encoder_lr_scale, bool)
        or not math.isfinite(float(encoder_lr_scale))
        or float(encoder_lr_scale) <= 0.0
    ):
        raise ValueError("encoder_lr_scale must be a finite positive float")
    scale = float(encoder_lr_scale)
    base_lr = float(lr)

    if scale == 1.0:
        matrices, decay_params, no_decay_params = partition_exposure_parameters(model)
        muon = torch.optim.Muon(
            matrices,
            lr=base_lr,
            momentum=momentum,
            nesterov=True,
            weight_decay=weight_decay,
            adjust_lr_fn="match_rms_adamw",
        )
        adamw = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=base_lr,
            betas=betas,
        )
        return muon, adamw

    split = partition_exposure_encoder_decoder_parameters(model)
    enc_lr = base_lr * scale
    muon_groups = [
        group
        for group in (
            {"params": split["enc_muon"], "lr": enc_lr, "lr_scale": scale, "role": "encoder"},
            {"params": split["dec_muon"], "lr": base_lr, "lr_scale": 1.0, "role": "decoder"},
        )
        if group["params"]
    ]
    muon = torch.optim.Muon(
        muon_groups,
        lr=base_lr,
        momentum=momentum,
        nesterov=True,
        weight_decay=weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )
    adamw = torch.optim.AdamW(
        [
            {"params": split["enc_decay"], "lr": enc_lr, "weight_decay": weight_decay, "lr_scale": scale, "role": "encoder"},
            {"params": split["enc_no_decay"], "lr": enc_lr, "weight_decay": 0.0, "lr_scale": scale, "role": "encoder"},
            {"params": split["dec_decay"], "lr": base_lr, "weight_decay": weight_decay, "lr_scale": 1.0, "role": "decoder"},
            {"params": split["dec_no_decay"], "lr": base_lr, "weight_decay": 0.0, "lr_scale": 1.0, "role": "decoder"},
        ],
        lr=base_lr,
        betas=betas,
    )
    return muon, adamw


def partition_pretrainer_parameters(
    trainer: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split pretrainer parameters into Muon block matrices, AdamW decay weights, and AdamW zero-decay parameters."""
    base = unwrap_model(trainer)
    blocks = (
        list(base.encoder.frame_blocks)
        + list(base.encoder.exchange_blocks)
        + [base.cross]
        + [head.cross for head in base.source_heads.values()]
    )
    return _partition_psfr_parameters(base, blocks)


def build_pretrainer_optimizers(
    trainer: nn.Module,
    *,
    lr: float = 2e-4,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.05,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Use Muon for hidden transformer block matrices and 2-group AdamW (decay / no_decay) for remaining pretrainer parameters."""
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "Pretraining requires PyTorch 2.7+ with torch.optim.Muon and match_rms_adamw"
        )
    momentum, betas = _validate_psfr_optimizer_moments(momentum, betas)
    matrices, decay_params, no_decay_params = partition_pretrainer_parameters(trainer)
    muon = torch.optim.Muon(
        matrices,
        lr=lr,
        momentum=momentum,
        nesterov=True,
        weight_decay=weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )
    adamw = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )
    return muon, adamw


def _resolve_param_list(
    pool: torch.optim.Optimizer | Iterable[nn.Parameter],
) -> list[nn.Parameter]:
    if isinstance(pool, torch.optim.Optimizer):
        return [p for pg in pool.param_groups for p in pg["params"]]
    return list(pool)


def clip_psfr_grad_norms(
    muon_pool: torch.optim.Optimizer | Iterable[nn.Parameter],
    adamw_pool: torch.optim.Optimizer | Iterable[nn.Parameter],
    max_norm: float = 1.0,
) -> tuple[float, float]:
    """Clip Muon and AdamW gradient Euclidean norms independently (raising on NaN/Inf) and return pre-clip norms."""
    if isinstance(max_norm, bool) or not math.isfinite(float(max_norm)) or float(max_norm) < 0.0:
        raise ValueError("max_norm must be a finite nonnegative float")
    bound = float(max_norm) if float(max_norm) > 0.0 else math.inf
    m_params = _resolve_param_list(muon_pool)
    a_params = _resolve_param_list(adamw_pool)
    muon_norm = (
        float(torch.nn.utils.clip_grad_norm_(m_params, bound, error_if_nonfinite=True).item())
        if m_params
        else 0.0
    )
    adamw_norm = (
        float(torch.nn.utils.clip_grad_norm_(a_params, bound, error_if_nonfinite=True).item())
        if a_params
        else 0.0
    )
    return muon_norm, adamw_norm


__all__ = [
    "build_exposure_optimizers",
    "build_hybrid_optimizers",
    "build_optimizers",
    "build_pretrainer_optimizers",
    "clear_encoder_grads",
    "clip_psfr_grad_norms",
    "freeze_encoder_for_step",
    "get_lr",
    "partition_exposure_encoder_decoder_parameters",
    "partition_exposure_parameters",
    "partition_pretrainer_parameters",
    "set_all_lrs",
    "set_lr",
    "split_muon_adamw_params",
    "step_hybrid_optimizers",
    "step_optimizers",
    "zero_optimizers",
]
