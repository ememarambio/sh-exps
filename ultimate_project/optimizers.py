# src/ultimate_project/optimizers.py
import torch
import torch.nn as nn
from ultimate_project.distributed import unwrap_model


def set_lr(optimizer, lr):
    for pg in optimizer.param_groups:
        pg["lr"] = lr

def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]

def set_optimizer_lr(optimizer, lr):
    for pg in optimizer.param_groups:
        pg["lr"] = lr

def split_muon_adamw_params(model):
    base = unwrap_model(model)

    muon_params = []
    adamw_params = []
    muon_names = []
    adamw_names = []
    seen = set()

    for module_name, module in base.named_modules():
        for param_name, p in module.named_parameters(recurse=False):
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))

            full_name = f"{module_name}.{param_name}" if module_name else param_name

            use_muon = (
                isinstance(module, nn.Linear)
                and param_name == "weight"
                and p.ndim == 2
            )

            if use_muon:
                muon_params.append(p)
                muon_names.append(full_name)
            else:
                adamw_params.append(p)
                adamw_names.append(full_name)

    return muon_params, adamw_params, muon_names, adamw_names

def build_hybrid_optimizers(model, args):
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "This PyTorch build does not expose torch.optim.Muon. "
            "Install a PyTorch version/nightly that includes it."
        )

    muon_params, adamw_params, muon_names, adamw_names = split_muon_adamw_params(model)

    adamw_optimizer = torch.optim.AdamW(
            adamw_params,
            lr=args.lr,
            betas=(args.beta1, args.adamw_beta2),
            eps=args.adamw_eps,
            weight_decay=args.weight_decay,
        )

    if len(muon_params) == 0:
        print("No Muon-eligible parameters were found.")
        return None, adamw_optimizer, None, adamw_names

    muon_optimizer = torch.optim.Muon(
        muon_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        adjust_lr_fn="match_rms_adamw"
    )

    return muon_optimizer, adamw_optimizer, muon_names, adamw_names


def zero_optimizers(*optimizers):
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)


def set_all_lrs(lr, *optimizers):
    for opt in optimizers:
        for pg in opt.param_groups:
            pg["lr"] = lr

def step_hybrid_optimizers(model, muon_optimizer, adamw_optimizer, scaler, clip_grad):
    if scaler.is_enabled():
        if clip_grad > 0:
            scaler.unscale_(muon_optimizer)
            scaler.unscale_(adamw_optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(muon_optimizer)
        scaler.step(adamw_optimizer)
        scaler.update()
    else:
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        if muon_optimizer is not None:
            muon_optimizer.step()
            adamw_optimizer.step()
            zero_optimizers(muon_optimizer, adamw_optimizer)
        else:
            adamw_optimizer.step()
            zero_optimizers(adamw_optimizer)
