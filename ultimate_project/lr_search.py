# src/ultimate_project/lr_search.py
import torch
import torch.nn.functional as F
import math
import os
import csv

from tqdm.auto import tqdm

from ultimate_project.distributed import seed_everything, make_batched_pupil
from ultimate_project.data import build_train_loader, build_val_loader 
from ultimate_project.lr_schedules import linear_warmup_lr, exp_lr, resolve_qr_lr_bounds, suggest_lr_window
from ultimate_project.optimizers import set_lr, set_all_lrs, step_hybrid_optimizers, build_hybrid_optimizers
from ultimate_project.constants import LOG_SCALARS_EVERY, LOG_HIST_EVERY

def sobol_sample_adamw(draws, lr_low, lr_high, beta1_low, beta1_high,
                       weight_decay_low, weight_decay_high, seed):
    assert draws > 0
    assert 0.0 < lr_low <= lr_high
    assert 0.0 < beta1_low < beta1_high < 1.0
    assert 0.0 < weight_decay_low <= weight_decay_high

    engine = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=seed)
    pts = engine.draw(draws).cpu().numpy()

    log_lr_low = math.log(lr_low)
    log_lr_high = math.log(lr_high)

    # preserve your existing transformed-space search for beta1
    log_om_low = math.log(1.0 - beta1_high)
    log_om_high = math.log(1.0 - beta1_low)

    log_wd_low = math.log(weight_decay_low)
    log_wd_high = math.log(weight_decay_high)

    configs = []
    for trial_idx, (u_lr, u_b1, u_wd) in enumerate(pts):
        lr = math.exp(log_lr_low + u_lr * (log_lr_high - log_lr_low))
        one_minus_beta1 = math.exp(log_om_low + u_b1 * (log_om_high - log_om_low))
        beta1 = 1.0 - one_minus_beta1
        weight_decay = math.exp(log_wd_low + u_wd * (log_wd_high - log_wd_low))

        configs.append(
            {
                "trial": trial_idx,
                "lr": lr,
                "beta1": beta1,
                "weight_decay": weight_decay,
            }
        )
    return configs

def run_short_adamw_trial(model_ctor, args, device, lr, beta1, weight_decay):
    from ultimate_project.train import evaluate_small, make_scaler
    from ultimate_project.precision import autocast_context
    fixed_seed = args.trial_seed if args.trial_seed is not None else args.seed
    seed_everything(fixed_seed, rank=0)
    torch.cuda.empty_cache()

    model, pupil = model_ctor()
    model = model.to(device)
    pupil = pupil.to(device)

    initial_lr = args.qr_warmup_init_lr if args.qr_warmup_steps > 0 else lr
    if args.unet:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=initial_lr,
            betas=(beta1, args.adamw_beta2),
            eps=args.adamw_eps,
            weight_decay=weight_decay,
        )
    else:
        muon_optimizer, adamw_optimizer, muon_names, adamw_names = build_hybrid_optimizers(model, args)
    scaler = make_scaler(device, args.precision)

    train_loader = build_train_loader(args)
    val_loader = build_val_loader(args)
    train_iter = iter(train_loader)

    model.train()
    if args.unet:
        optimizer.zero_grad(set_to_none=True)
    else:
        adamw_optimizer.zero_grad(set_to_none=True)
        muon_optimizer.zero_grad(set_to_none=True)
    ema = None
    ema_beta = 0.98
    records = []
    best_smooth= float("inf")

    pbar = tqdm(
            total=args.sweep_steps,
            desc=f"adamW trial lr={lr:.3e}|beta1={beta1:.2f}|wd={weight_decay:.2e}",
            disable=args.no_tqdm,
            dynamic_ncols=True,
            mininterval=args.tqdm_mininterval,
            leave=True,
        )

    for step in range(args.sweep_steps):
        step_lr = linear_warmup_lr(
            step_idx=step,
            warmup_steps=args.qr_warmup_steps,
            lr_start=args.qr_warmup_init_lr,
            lr_target=lr,
        )
        if args.unet:
            set_lr(optimizer, step_lr)
        else:
            set_all_lrs(step_lr, muon_optimizer, adamw_optimizer)

        frame, phase = next(train_iter)
        frame = frame.to(device, non_blocking=True)
        phase = phase.to(device, non_blocking=True)
        pupil_batch = make_batched_pupil(pupil, frame.shape[0])

        with autocast_context(device, args.precision):
            if args.unet:
                pred = model(frame, pupil_batch, phase.shape[-2], phase.shape[-1])
                loss = F.mse_loss(pred, phase)
            elif args.densevit:
                pred = model(frame)
                loss = F.mse_loss(pred, phase)
            else:
                phase_sparse, query_idx = model(frame, pupil_batch, phase.shape[-2], 
                                                phase.shape[-1], num_queries=512, return_sparse=True,
                )
                gt_sparse = phase.view(phase.shape[0], -1).gather(1, query_idx)
                loss = F.mse_loss(phase_sparse, gt_sparse)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            if args.unet:
                optimizer.step()

            else:
                step_hybrid_optimizers(
                                    model=model,
                                    muon_optimizer=muon_optimizer,
                                    adamw_optimizer=adamw_optimizer,
                                    scaler=scaler,
                                    clip_grad=args.clip_grad,
                                    )
        if args.unet:
            optimizer.zero_grad(set_to_none=True)

        raw_loss = loss.detach().float().item()
        ema = raw_loss if ema is None else ema_beta * ema + (1.0 - ema_beta) * raw_loss
        pbar.set_postfix(
                        upd=f"{step}",
                        loss=f"{loss.item():.4e}",
                        lr=f"{lr:.2e}",
                        mem=f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                        refresh=False,
                    )
        pbar.update(1)
        smooth = ema / (1.0 - ema_beta ** (step + 1))
        best_smooth = min(best_smooth, smooth)

        if step > 100:
            if not math.isfinite(smooth):
                print("Stopping trial test: non-finite smoothed loss.", flush=True)
                records.append(
                    {
                        "step": step,
                        "lr": step_lr,          # actual LR used this step
                        "target_lr": lr,        # sampled target LR after warmup
                        "beta1": beta1,
                        "weight_decay": weight_decay,
                        "trainloss": raw_loss,
                        "smoothtrainloss": ema,
                        "valloss": 1e5,
                    })
                break
            if smooth > args.diverge_factor * best_smooth:
                print("Stopping trial test: loss diverged.", flush=True)
                records.append(
                    {
                        "step": step,
                        "lr": step_lr,          # actual LR used this step
                        "target_lr": lr,        # sampled target LR after warmup
                        "beta1": beta1,
                        "weight_decay": weight_decay,
                        "trainloss": raw_loss,
                        "smoothtrainloss": ema,
                        "valloss": 1e5,
                    })
                
                break

        if (step + 1) % LOG_SCALARS_EVERY == 0 or (step + 1) == args.sweep_steps:
            val_pbar = tqdm(
                    total=args.val_batches,  # rough number of batches for 50 shards of val set
                    desc=f"val {step+1}/{args.sweep_steps}",
                    disable=args.no_tqdm,
                    dynamic_ncols=True,
                    mininterval=args.tqdm_mininterval,
                    leave=True,
                )
            val_stats = evaluate_small(
                model=model,
                pupil=pupil,
                valloader=val_loader,
                device=device,
                pbar=val_pbar,
                run_dense=False,
                main_process=True,
                args=args
            )
            val_pbar.close()
            val_loss = None if val_stats is None else val_stats["val_loss"]

            records.append(
                {
                    "step": step,
                    "lr": step_lr,          # actual LR used this step
                    "target_lr": lr,        # sampled target LR after warmup
                    "beta1": beta1,
                    "weight_decay": weight_decay,
                    "trainloss": raw_loss,
                    "smoothtrainloss": ema,
                    "valloss": val_loss,
                }
            )
    pbar.close()

    return {
        "lr": lr,
        "beta1": beta1,
        "weight_decay": weight_decay,
        "trainlossema": ema,
        "valloss": None if len(records) == 0 else records[-1]["valloss"],
        "records": records,
    }

def run_lr_range_test(model, pupil, optimizer, args, device):
    from ultimate_project.train import evaluate_small, make_scaler
    from ultimate_project.precision import autocast_context
    pupil_batch = make_batched_pupil(pupil, int(args.batch_size))
    train_loader = build_train_loader(args)
    val_loader = build_val_loader(args)
    train_iter = iter(train_loader)
    scaler = make_scaler(device, args.precision)
    if args.densevit:
        adamw_optimizer, muon_optimizer = optimizer

    model.train()
    if args.densevit:
        adamw_optimizer.zero_grad(set_to_none=True)
        muon_optimizer.zero_grad(set_to_none=True)
        set_all_lrs(args.lr_min, muon_optimizer, adamw_optimizer)
    else:
        optimizer.zero_grad(set_to_none=True)
        set_lr(optimizer, args.lr_min)

    beta = args.lr_beta
    avg_loss = 0.0
    best_smooth = float("inf")
    records = []

    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, args.lr_log_csv)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["step", "lr", "train_loss", "smooth_train_loss", "val_loss"]
        )
        writer.writeheader()

        for step in range(args.lr_test_steps):
            lr = exp_lr(step, args.lr_test_steps, args.lr_min, args.lr_max)
            if args.densevit:
                set_all_lrs(lr, muon_optimizer, adamw_optimizer)
            else:
                set_lr(optimizer, lr)

            frame, phase = next(train_iter)
            frame = frame.to(device, non_blocking=True)
            phase = phase.to(device, non_blocking=True)

            with autocast_context(device, args.precision):
                if args.unet:
                    pred = model(frame, pupil_batch, phase.shape[-2], phase.shape[-1])
                    loss = F.mse_loss(pred, phase)
                elif args.densevit:
                    pred = model(frame)
                    loss = F.mse_loss(pred, phase)
                else:
                    phase_sparse, query_idx = model(frame, pupil_batch, pupil.shape[-2],
                                                    pupil.shape[-1], num_queries=512,
                                                    return_sparse=True)
                    gt_sparse = phase.view(phase.shape[0], -1).gather(1, query_idx)
                    loss = F.mse_loss(phase_sparse, gt_sparse)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if args.clip_grad > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                if args.densevit:
                    step_hybrid_optimizers(
                                    model=model,
                                    muon_optimizer=muon_optimizer,
                                    adamw_optimizer=adamw_optimizer,
                                    scaler=scaler,
                                    clip_grad=args.clip_grad,
                                )
                else:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)



            raw_loss = loss.detach().float().item()
            avg_loss = beta * avg_loss + (1.0 - beta) * raw_loss
            smooth = avg_loss / (1.0 - beta ** (step + 1))
            best_smooth = min(best_smooth, smooth)

            valstats = None
            if val_loader is not None and (step % args.val_every == 0 or step == args.lr_test_steps - 1):
                valstats = evaluate_small(
                    model=model,
                    pupil=pupil,
                    valloader=val_loader,
                    device=device,
                    run_dense=False,
                    args=args,
                )

            val_loss = None if valstats is None else valstats["val_loss"]

            row = {
                "step": step,
                "lr": lr,
                "train_loss": raw_loss,
                "smooth_train_loss": smooth,
                "val_loss": val_loss,
            }
            writer.writerow(row)
            records.append(row)

            if step % 50 == 0:
                print(
                    f"step={step:04d} lr={lr:.3e} "
                    f"train={raw_loss:.8f} smooth={smooth:.8f} "
                    f"val={val_loss if val_loss is not None else float('nan'):.8f}",
                    f"mem={torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                    flush=True,
                )

            if step > 30:
                if not math.isfinite(smooth):
                    print("Stopping LR test: non-finite smoothed loss.", flush=True)
                    break
                if smooth > args.diverge_factor * best_smooth:
                    print("Stopping LR test: loss diverged.", flush=True)
                    break

    suggestion = suggest_lr_window(records)
    print(f"\nSaved LR test log to: {csv_path}")
    if suggestion is not None:
        print(f"Anchor LR: {suggestion['anchor_lr']:.3e}")
        print("Suggested constant-LR sweep:",
              " ".join(f"{x:.3e}" for x in suggestion["test_lrs"]))
    else:
        print("Not enough stable points to suggest an LR window yet.")

    return records

def run_const_lr_sweep(model_ctor, args, device):
    assert args.val_shards is not None, "--val-shards is required for constlrsweep"

    lr_low, lr_high = resolve_qr_lr_bounds(args)

    configs = sobol_sample_adamw(
        draws=args.qr_draws,
        lr_low=lr_low,
        lr_high=lr_high,
        beta1_low=args.qr_beta1_min,
        beta1_high=args.qr_beta1_max,
        weight_decay_low=args.qr_weight_decay_min,
        weight_decay_high=args.qr_weight_decay_max,
        seed=args.seed,
    )

    results = []
    os.makedirs(args.outdir, exist_ok=True)

    out_csv = os.path.join(args.outdir, args.qr_log_csv)
    trace_dir = os.path.join(args.outdir, args.qr_trace_dir)
    os.makedirs(trace_dir, exist_ok=True)

    for cfg in configs:
        result = run_short_adamw_trial(
            model_ctor=model_ctor,
            args=args,
            device=device,
            lr=cfg["lr"],
            beta1=cfg["beta1"],
            weight_decay=cfg["weight_decay"],
        )

        summary_row = {
            "trial": cfg["trial"],
            "lr": result["lr"],
            "beta1": result["beta1"],
            "weight_decay": result["weight_decay"],
            "trainlossema": result["trainlossema"],
            "valloss": result["valloss"],
        }
        results.append(summary_row)

        trial_csv = os.path.join(trace_dir, f"trial-{cfg['trial']:03d}.csv")
        with open(trial_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "step",
                    "lr",
                    "target_lr",
                    "beta1",
                    "weight_decay",
                    "trainloss",
                    "smoothtrainloss",
                    "valloss",
                ],
            )
            writer.writeheader()
            writer.writerows(result["records"])

        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["trial", "lr", "beta1", "weight_decay", "trainlossema", "valloss"],
            )
            writer.writeheader()
            writer.writerows(results)

    best = min(results, key=lambda x: x["valloss"])
    print(
        f"Best trial {best['trial']:02d} "
        f"lr={best['lr']:.3e} "
        f"beta1={best['beta1']:.5f} "
        f"weight_decay={best['weight_decay']:.3e} "
        f"valloss={best['valloss']:.6f}"
    )

