# src/ultimate_project/train.py
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import math
import numpy as np
import time
import torch.distributed as dist
import torch.nn.functional as F
import poppy
import astropy.units as u
from tqdm.auto import tqdm
from torch.utils.tensorboard import SummaryWriter
from itertools import islice
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.transforms import Resize, InterpolationMode

from ultimate_project.cli import parse_args
from ultimate_project.constants import LOG_FIG_EVERY, LOG_HIST_EVERY, LOG_SCALARS_EVERY, define_stats, WAVELENGTH_UM
from ultimate_project.checkpoints import (
    find_latest_checkpoint,
    resolve_resume_path,
    load_checkpoint,
    save_checkpoint,
)
from ultimate_project.data.loaders import (
    build_loader,
    build_train_loader,
    build_val_loader,
    build_test_loader,
    build_linear_test_loader,
    build_linear_calib_loader
    )
from ultimate_project.distributed import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    broadcast_object,
    optimizer_to_device,
    unwrap_model,
    make_batched_pupil,
    seed_everything,
)
from ultimate_project.flops import (
    UNetProfilerFlopConfig,
    DensePhaseUNetProfilerFlopCounter,
    DensePhaseUNetTensorBoardLogger,
    DenseViT5FlopConfig,
    DenseViT5FlopCounter,
    DenseViT5TensorBoardLogger,
    flops_to_pfd,
    pfd_to_flops)
from ultimate_project.lr_search import run_lr_range_test, run_const_lr_sweep
from ultimate_project.lr_schedules import linear_warmup_lr, linear_cooldown_lr
from ultimate_project.metrics import calculate_mse, reduce_mean, reduce_sum_count
from ultimate_project.models.shvit import SHViT, D4RTLikeEncoder, D4RTLikeDecoder
from ultimate_project.models.unet import DensePhaseUNet
from ultimate_project.models.densevit import ViT5encoder, denseViT5
from ultimate_project.models.linear import (
    calculate_average_frame,
    extract_subapertures,
    distance_matrix,
    cov_matrix,
    SHWFSModalMAPLiveReconstructor,
    SHWFSWeightedCentroid,
    ) 
from ultimate_project.optimizers import (
    set_lr,
    get_lr,
    set_optimizer_lr,
    split_muon_adamw_params,
    build_hybrid_optimizers,
    zero_optimizers,
    set_all_lrs,
    step_hybrid_optimizers,
)
from ultimate_project.precision import autocast_context
from ultimate_project.transforms import PhaseMicronsToRad, PhaseRadToMicrons, TupleTransform
from ultimate_project.visualization import (
    log_validation_figure_from_batch,
    log_model_histograms,
    show_batch_training,
    log_line,
)
from pathlib import Path

@torch.no_grad()
def evaluate_dense_rmse_subset(model, pupil, valloader, device,
                               precision, max_batches=1, max_samples=8,
                               fillvalue=0.0):
    if valloader is None:
        return None

    was_training = model.training
    model.eval()

    pupil = pupil.to(device)
    rmses = []
    seen = 0

    for frame, phase in islice(iter(valloader), max_batches):
        if seen >= max_samples:
            break

        take = min(frame.shape[0], max_samples - seen)
        frame = frame[:take].to(device, non_blocking=True)
        phase = phase[:take].to(device, non_blocking=True)

        H, W = phase.shape[-2], phase.shape[-1]
        pupil_batch = make_batched_pupil(pupil, take)

        with autocast_context(device, precision):
            pred_dense = model(
                frame,
                pupil_batch,
                H,
                W,
                fill_value=fillvalue,
                return_sparse=False,
            )

        if pred_dense.ndim == 3:
            pred_dense = pred_dense.unsqueeze(1)

        for b in range(take):
            rmses.append(torch.sqrt(calculate_mse(pred_dense[b, 0], phase[b, 0], pupil)).item())

        seen += take

    if was_training:
        model.train()

    if len(rmses) == 0:
        return None

    return float(sum(rmses) / len(rmses))

@torch.inference_mode()
def evaluate_rmse(model, pupil, loader, device, precision, main_process=True,
                  pbar=None, args=None):
    """
    Calculates RMS of the residuals of each predicted phase map compared to the ground truth.
    Only considers valid pixels within the pupil.
    Also calculates the marechal approximated strehl ratio.
    """
    model.eval()
    pupil = pupil.to(device)
    iterator = iter(loader)
    pupil_batch = make_batched_pupil(pupil, args.batch_size)
    save_path = Path(args.test_output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    mses = np.zeros(500)
    rmses = np.zeros(500)
    srs = np.zeros(500)
    i = 0
    j = 0
    for step, (frame, phase) in enumerate(iterator):
        frame = frame.to(device, non_blocking=True)
        phase = phase.to(device, non_blocking=True)
        with autocast_context(device, precision):
            if args.unet:
                pred = model(frame, pupil_batch)
            elif args.densevit:
                pred = model(frame)
            elif args.linear:
                _, pred = model(frame)
            free_mem, total_mem = torch.cuda.mem_get_info()
            batch_mse = calculate_mse(pred, phase, pupil)  # in microns^2
            batch_rmse = torch.sqrt(batch_mse)  # in microns
            batch_SR = torch.exp(-batch_mse * (2. * torch.pi) ** 2. / (WAVELENGTH_UM ** 2.))  # radians
            mses[j] = batch_mse.item()
            rmses[j] = batch_rmse.item()
            srs[j] = batch_SR.item()
            j += 1
        if (step + 1) % 500 == 0:
            np.save(save_path / f"mse_{i}.npy", mses)
            np.save(save_path / f"rmse_{i}.npy", rmses)
            np.save(save_path / f"SR_{i}.npy", srs)
            i += 1
            j = 0
        if pbar is not None and main_process:
            pbar.set_postfix(mem=f"{free_mem/1e9:.2f}/{total_mem/1e9:.2f} GB", refresh=False)
            pbar.update()

@torch.inference_mode()
def evaluate_klmode_variance(model, pupil, loader, device, precision, kl_modes_2d, main_process=True,
                  pbar=None, args=None):
    """
    Calculates variance of the residuals of the model for each kl mode.
    Only considers valid pixels within the pupil.
    """
    pupil = pupil.to(device)
    pupil_mask = pupil == 1
    pupil_batch = make_batched_pupil(pupil, args.batch_size)
    save_path = Path(args.test_output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    num_modes = 2500
    if args.linear:
        total_samples = 500 * 180 
        kl_gt    = torch.zeros((num_modes, total_samples), dtype=torch.float32, device="cuda")
        kl_CRLB  = torch.zeros((num_modes, total_samples), dtype=torch.float32, device="cuda")
        kl_WCoG  = torch.zeros((num_modes, total_samples), dtype=torch.float32, device="cuda")
    else:
        total_samples = 500 * 200
        kl_model = torch.zeros((num_modes, total_samples), dtype=torch.float32, device="cuda")
    A = kl_modes_2d.reshape(num_modes, -1).T
    start_idx = 0
    
    for frame, signal_frame, gt in loader:
        gt = gt.to(device="cuda", non_blocking=True)
        frame = frame.to(device="cuda", non_blocking=True)
        batch_size = frame.shape[0]
        end_idx = start_idx + batch_size
        with autocast_context(device, precision):
            if args.unet:
                pred = model(frame, pupil_batch)
                res = pred - gt
                res_mean = torch.mean(res[:, :, pupil_mask], dim=(-1), keepdim=True)
                res[:, :, pupil_mask] -= res_mean
                B = res.reshape(batch_size, -1).T.to(dtype=A.dtype)
                solution = torch.linalg.lstsq(A, B).solution # Shape: [2500, batch_size] on GPU
                kl_model[:, start_idx:end_idx].copy_(solution)
            elif args.densevit:
                pred = model(frame)
                res = pred - gt
                res_mean = torch.mean(res[:, :, pupil_mask], dim=(-1), keepdim=True)
                res[:, :, pupil_mask] -= res_mean
                B = res.reshape(batch_size, -1).T.to(dtype=A.dtype)
                solution = torch.linalg.lstsq(A, B).solution # Shape: [2500, batch_size] on GPU
                kl_model[:, start_idx:end_idx].copy_(solution)
            elif args.linear:
                _, pred = model[0](frame)
                _, CRLB_pred = model[1](frame)
                if pred.dim() == 3:
                    pred = pred.unsqueeze(1)
                if CRLB_pred.dim() == 3:
                    CRLB_pred = CRLB_pred.unsqueeze(1)
                res = pred - gt
                res_mean = torch.mean(res[:, :, pupil_mask], dim=(-1), keepdim=True)
                res[:, :, pupil_mask] -= res_mean
                B = res.reshape(batch_size, -1).T
                solution = torch.linalg.lstsq(A, B).solution # Shape: [2500, batch_size] on GPU
                kl_WCoG[:, start_idx:end_idx].copy_(solution)
                
                res_CRLB = CRLB_pred - gt
                res_CRLB_mean = torch.mean(res_CRLB[:, :, pupil_mask], dim=(-1), keepdim=True)
                res_CRLB[:, :, pupil_mask] -= res_CRLB_mean
                B = res_CRLB.reshape(batch_size, -1).T
                solution = torch.linalg.lstsq(A, B).solution
                kl_CRLB[:, start_idx:end_idx].copy_(solution)

                gt_mean = torch.mean(gt[:, :, pupil_mask], dim=(-1), keepdim=True)
                gt_centered = gt.clone()
                gt_centered[:, :, pupil_mask] -= gt_mean
                B = gt_centered.reshape(batch_size, -1).T
                solution = torch.linalg.lstsq(A, B).solution
                kl_gt[:, start_idx:end_idx].copy_(solution)
                
            free_mem, total_mem = torch.cuda.mem_get_info()
        start_idx = end_idx
        if pbar is not None and main_process:
            pbar.set_postfix(mem=f"{free_mem/1e9:.2f}/{total_mem/1e9:.2f} GB", refresh=False)
            pbar.update()

    if args.unet:
        kl_model = kl_model.cpu().numpy()
        np.save(save_path / f"kl_unet.npy", kl_model)
    elif args.densevit:
        kl_model = kl_model.cpu().numpy()
        np.save(save_path / f"kl_vit.npy", kl_model)
    elif args.linear:
        # kl_gt = kl_gt.cpu().numpy()
        kl_CRLB = kl_CRLB.cpu().numpy()
        kl_WCoG = kl_WCoG.cpu().numpy()
        # np.save(save_path / f"kl_gt.npy", kl_gt)
        np.save(save_path / f"kl_CRLB.npy", kl_CRLB)
        np.save(save_path / f"kl_WCoG.npy", kl_WCoG)


@torch.inference_mode()
def evaluate_rmse_noisetest(model, pupil, loader, device, precision, main_process=True,
                  pbar=None, args=None):
    """
    Calculates RMS of the residuals of each predicted phase map compared to the ground truth.
    Only considers valid pixels within the pupil.
    Also calculates the marechal approximated strehl ratio.
    """
    pupil = pupil.to(device)
    iterator = iter(loader)
    pupil_batch = make_batched_pupil(pupil, args.batch_size)
    save_path = Path(args.test_output_dir)
    signal_path = save_path / "signal"
    full_path = save_path / "full"
    meas_path = save_path / "meas"
    signal_path.mkdir(parents=True, exist_ok=True)
    full_path.mkdir(parents=True, exist_ok=True)
    meas_path.mkdir(parents=True, exist_ok=True)
    mses         = np.zeros(500)
    rmses        = np.zeros(500)
    srs          = np.zeros(500)
    signal_mses  = np.zeros(500)
    signal_rmses = np.zeros(500)
    signal_srs   = np.zeros(500)
    meas_mses    = np.zeros(500)
    meas_rmses   = np.zeros(500)
    meas_srs     = np.zeros(500)
    i = 0
    j = 0
    for step, (frame, signal_frame, phase) in enumerate(iterator):
        frame = frame.to(device, non_blocking=True)
        signal_frame = signal_frame.to(device, non_blocking=True)
        phase = phase.to(device, non_blocking=True)
        with autocast_context(device, precision):
            if args.unet:
                pred = model(frame, pupil_batch)
                signal_pred = model(signal_frame, pupil_batch)
            elif args.densevit:
                pred = model(frame)
                signal_pred = model(signal_frame)
            elif args.linear:
                _, pred = model[0](frame)
                _, signal_pred = model[1](signal_frame)
            meas_pred = pred - signal_pred
            free_mem, total_mem = torch.cuda.mem_get_info()
            # full frame
            batch_mse = calculate_mse(pred, phase, pupil)  # in microns^2
            batch_rmse = torch.sqrt(batch_mse)  # in microns
            batch_SR = torch.exp(-batch_mse * (2. * torch.pi) ** 2. / (WAVELENGTH_UM ** 2.))  # radians
            mses[j] = batch_mse.item()
            rmses[j] = batch_rmse.item()
            srs[j] = batch_SR.item()
            # signal frame
            signal_batch_mse = calculate_mse(signal_pred, phase, pupil)  # in microns^2
            signal_batch_rmse = torch.sqrt(signal_batch_mse)  # in microns
            signal_batch_SR = torch.exp(-signal_batch_mse * (2. * torch.pi) ** 2. / (WAVELENGTH_UM ** 2.))  # radians
            signal_mses[j] = signal_batch_mse.item()
            signal_rmses[j] = signal_batch_rmse.item()
            signal_srs[j] = signal_batch_SR.item()
            # full - signal = measurement frame
            meas_batch_mse = torch.mean(torch.square(meas_pred)) - torch.square(torch.mean(meas_pred))  # in microns^2
            meas_batch_rmse = torch.sqrt(meas_batch_mse)  # in microns
            meas_batch_SR = torch.exp(-meas_batch_mse * (2. * torch.pi) ** 2. / (WAVELENGTH_UM ** 2.))  # radians
            meas_mses[j] = meas_batch_mse.item()
            meas_rmses[j] = meas_batch_rmse.item()
            meas_srs[j] = meas_batch_SR.item()
            j += 1
        if (step + 1) % 500 == 0:
            np.save(full_path / f"mse_{i}.npy", mses)
            np.save(full_path / f"rmse_{i}.npy", rmses)
            np.save(full_path / f"SR_{i}.npy", srs)
            np.save(signal_path / f"mse_{i}.npy", signal_mses)
            np.save(signal_path / f"rmse_{i}.npy", signal_rmses)
            np.save(signal_path / f"SR_{i}.npy", signal_srs)
            np.save(meas_path / f"mse_{i}.npy", meas_mses)
            np.save(meas_path / f"rmse_{i}.npy", meas_rmses)
            np.save(meas_path / f"SR_{i}.npy", meas_srs)
            i += 1
            j = 0
        if pbar is not None and main_process:
            pbar.set_postfix(mem=f"{free_mem/1e9:.2f}/{total_mem/1e9:.2f} GB", refresh=False)
            pbar.update()


def make_scaler(device, precision):
    # use GradScaler only for fp16
    enabled = (device.type == "cuda" and precision == "fp16")
    return torch.amp.GradScaler("cuda", enabled=enabled)

@torch.no_grad()
def evaluate_small(model, pupil, valloader, device,
                   dense_rmse_batches=1, dense_rmse_samples=8,
                   run_dense=False, pbar=None, main_process=False,
                   distributed=False, args=None):
    if valloader is None:
        return None
    precision = args.precision
    max_batches = args.val_batches
    was_training = model.training
    model.eval()

    pupil = pupil.to(device)
    total_loss = 0.0
    num_batches = 0

    iterator = iter(valloader) if max_batches is None else islice(iter(valloader), max_batches)

    for step, (frame, phase) in enumerate(iterator):
        
        frame = frame.to(device, non_blocking=True)
        phase = phase.to(device, non_blocking=True)

        H, W = phase.shape[-2], phase.shape[-1]
        pupil_batch = make_batched_pupil(pupil, frame.shape[0])

        with autocast_context(device, precision):
            if args.unet:
                pred = model(frame, pupil_batch)
                loss = F.mse_loss(pred, phase)
            elif args.densevit:
                pred = model(frame)
                loss = F.mse_loss(pred, phase)
            else:
                phase_sparse, query_idx = model(frame, pupil_batch, H, W,
                                                num_queries=512, 
                                                return_sparse=True)
                gt_sparse = phase.view(phase.shape[0], -1).gather(1, query_idx)
                loss = F.mse_loss(phase_sparse, gt_sparse)
        total_loss += loss.detach().float().item()
        num_batches += 1
        if pbar is not None and main_process:
            pbar.set_postfix(val_local=f"{total_loss / max(1, num_batches):.4e}", refresh=False)
            pbar.update(1)

        global_loss_sum, global_num_batches = reduce_sum_count(
            total_loss, num_batches, device=device, 
            distributed=distributed)

        val_loss = global_loss_sum / max(1, global_num_batches)
        # dense_rmse = None
        # if run_dense:
        #     dense_rmse_local = evaluate_dense_rmse_subset(
        #         model=model,
        #         pupil=pupil,
        #         valloader=valloader,
        #         device=device,
        #         precision=precision,
        #         max_batches=dense_rmse_batches,
        #         max_samples=dense_rmse_samples,
        #     )
        #     if dense_rmse_local is not None:
        #         dense_sum, dense_count = reduce_sum_count(
        #             dense_rmse_local,
        #             1,
        #             device=device,
        #             distributed=distributed,
        #         )
        #         dense_rmse = dense_sum / max(1, dense_count)

    if was_training:
        model.train()
    out = {"val_loss": val_loss}
    # if dense_rmse is not None:
    #     out["dense_rmse"] = dense_rmse
    return out

def build_kl_modes(args, device="cuda"):
    print("Defining pupil")
    #IRCS+AO188 pupil parameters
    sp_offset = 1.278  # Spider offset [m]
    sp_angle = 51.75   # Spider angle [deg]
    sp_thick = 0.224   # Spider thickness [m]

    # Subaru IRCS+AO188
    ap = poppy.CircularAperture(radius=7.92223/2.0*u.m)
    sec = poppy.AsymmetricSecondaryObscuration(
            secondary_radius=2.59767/2.0*u.m,
            support_angle=(90-sp_angle, 90+sp_angle, 270-sp_angle, 270+sp_angle),
            support_width=[sp_thick, sp_thick, sp_thick, sp_thick],
            support_offset_x=[-sp_offset/2., -sp_offset/2., sp_offset/2., sp_offset/2.])
    pupil = poppy.CompoundAnalyticOptic(opticslist=[ap,sec], name='AO188+IRCS')
    mask = pupil.sample(npix=320, grid_size=7.92223, what='amplitude')
    if args.linear:
        pupil = torch.from_numpy(mask).to(device)

        resizer = Resize(size=(args.nsubaps, args.nsubaps), interpolation=InterpolationMode.BILINEAR)
        # pupil for bg flux
        shpupil = resizer(pupil.unsqueeze(0)).squeeze() > 0.5
        print("building calib template")
        calib_loader = build_linear_calib_loader(args)
        template_frame = calculate_average_frame(calib_loader)
        template = extract_subapertures(args.nsubaps, template_frame)
        WCoG = SHWFSWeightedCentroid(template, sigma_ron=1.6, subap_mask=shpupil.flatten(), device=device)
    low_res_N = 64
    dx = 7.92223 / 320
    dx_low = dx * (mask.shape[-1] / low_res_N)
    mask_low = F.interpolate(torch.from_numpy(mask).to(device).unsqueeze(0).unsqueeze(0),
                    size=(low_res_N, low_res_N), mode="bilinear").squeeze() > 0
        # Extract physical coordinates for active pixels
    y_idx_low, x_idx_low = torch.where(mask_low)
    x_phys_low = (x_idx_low - low_res_N // 2) * dx_low
    y_phys_low = (y_idx_low - low_res_N // 2) * dx_low
    # compute downsampled distance
    r_matrix_low = torch.sqrt(
            (x_phys_low.unsqueeze(1) - x_phys_low.unsqueeze(0))**2 + 
            (y_phys_low.unsqueeze(1) - y_phys_low.unsqueeze(0))**2
        ).to(torch.float64)
    print("computing low res cov matrix")
    C_low = cov_matrix(r_matrix_low, r0=0.118, L0=20)

    # Piston carries massive variance that drowns out higher order modes.
    # We analytically project it out to stabilize the numerical solver.
    C_mean_row = C_low.mean(dim=0, keepdim=True)
    C_mean_col = C_low.mean(dim=1, keepdim=True)
    C_mean_all = C_low.mean()

    C_low_centered = C_low - C_mean_row - C_mean_col + C_mean_all
    print("computing kl modes low res")
    eigenvalues_low, eigenvectors_low = torch.linalg.eigh(C_low_centered)
    idx_sort = torch.argsort(eigenvalues_low, descending=True)
    num_modes = 2500
    eigenvalues_low = eigenvalues_low[idx_sort][:num_modes]
    eigenvectors_low = eigenvectors_low[:, idx_sort][:, :num_modes]

    kl_modes_2d = torch.zeros((num_modes, 64, 64), device=device, dtype=torch.float32)
    for idx in range(num_modes):
        kl_modes_2d[idx, mask_low] = eigenvectors_low[:, idx]

    # Nystrom extension to high res grid
    y_idx_high, x_idx_high = torch.where(torch.from_numpy(mask).to("cuda"))
    x_phys_high = (x_idx_high - mask.shape[-1] // 2) * dx
    y_phys_high = (y_idx_high - mask.shape[-1] // 2) * dx

    # cross covariance
    #distance between every high res pixel and every low res pixel
    r_cross = torch.sqrt(
            (x_phys_high.unsqueeze(1) - x_phys_low.unsqueeze(0))**2 + 
            (y_phys_high.unsqueeze(1) - y_phys_low.unsqueeze(0))**2
        )
    print("computing high res covariance matrix")
    C_cross = cov_matrix(r_cross, r0=0.118, L0=20)

    C_cross_mean_col = C_cross.mean(dim=1, keepdim=True) # E_low [N_high, 1]
    C_cross_mean_row = C_cross.mean(dim=0, keepdim=True) # E_high [1, N_low]
    C_cross_mean_all = C_cross.mean()

    C_cross_centered = C_cross - C_cross_mean_col - C_cross_mean_row + C_cross_mean_all
    print("computing high res kl modes")
    # nystrom formula = Phi_high = C_cross @ Phi_low @ diag(1 / lambda_low)
    torch.cuda.empty_cache()
    eigenvectors = torch.matmul(C_cross_centered, eigenvectors_low  / eigenvalues_low.unsqueeze(0))
    torch.cuda.empty_cache()
    # Ensure perfect discrete orthonormality on the high-res grid using QR
    Q, R_matrix = torch.linalg.qr(eigenvectors)

    # 2. Calculate the grid resolution ratio
    downsample_ratio = mask.shape[-1] / low_res_N  # e.g., 320 / 64 = 5

    # 3. Scale the low-res eigenvalues to the high-res grid (in rad^2)
    eigenvalues_rad2 = eigenvalues_low * (downsample_ratio ** 2)

    # 4. Convert the variances from rad^2 to microns^2 to match your OPD reconstructor
    conversion_factor = (WAVELENGTH_UM / (2 * torch.pi)) ** 2
    eigenvalues_um2 = eigenvalues_rad2 * conversion_factor

    eigenvalues = eigenvalues_um2
    N = 320
    kl_modes_2d = torch.zeros((num_modes, N, N), device=device, dtype=torch.float32)
    for idx in range(num_modes):
        kl_modes_2d[idx, mask > 0] = Q[:, idx]
    if args.linear:
        return kl_modes_2d, eigenvalues, mask, WCoG, calib_loader, pupil
    else:
        return kl_modes_2d

def main():
    
    torch.backends.cuda.enable_flash_sdp(True)  # Enable once
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    args = parse_args()
    define_stats(args)

    distributed, rank, local_rank, world_size, device = setup_distributed()
    seed_everything(args.seed, rank)
    if args.linear:
        def model_ctor():
            kl_modes_2d, eigenvalues, mask, WCoG, calib_loader, pupil = build_kl_modes(args)
            print("building reconstructor WCoG")
            R = SHWFSModalMAPLiveReconstructor(calib_loader,
                kl_modes=kl_modes_2d[:1000],
                variances=eigenvalues[:1000],
                wfs=WCoG, mask=torch.from_numpy(mask).to(device))
            print("building reconstructor CRLB")
            CRLB = SHWFSModalMAPLiveReconstructor(calib_loader,
                kl_modes=kl_modes_2d[:1000],
                variances=eigenvalues[:1000],
                wfs=WCoG, mask=torch.from_numpy(mask).to(device),
                signal=False,
                CRLB=True)
            return (R, CRLB), pupil, kl_modes_2d

    elif args.unet:
        def model_ctor():
            pupil = torch.from_numpy(np.load("pupil.npy"))
            model = DensePhaseUNet(in_chans=1, out_chans=1, base_ch=18, nSubaps=args.nsubaps)
            return model, pupil
    elif args.densevit:
        def model_ctor():
            pupil = torch.from_numpy(np.load("pupil.npy"))
            encoder = ViT5encoder(
                img_size=args.nsubaps * 8,
                nSubaps=args.nsubaps,
                in_chans=1,
                embed_dim=144,
                depth=12,
                num_heads=6,
                num_registers=4,
            )

            model = denseViT5(
                encoder=encoder,
                pupil_map=pupil,
                embed_dim=144,
                num_heads=6,
                decoder_depth=3,
            )

            return model, pupil
    else:
        def model_ctor():
            pupil = torch.from_numpy(np.load("pupil.npy"))
            encoder = D4RTLikeEncoder(
                img_size=8*8,
                nSubaps=8,
                in_chans=1,
                embed_dim=384,
                depth=12,
                num_heads=6,
                mlp_ratio=4.0,
                num_registers=4,
                layerscale_init=1e-4,
                rope_base=1e-4,
                reg_rope_base=1e-3
            )
            decoder = D4RTLikeDecoder(
                encoder_embed_dim=384,
                nSubaps=8,
                embed_dim=192,
                depth=4,
                num_heads=6,
                n_coords_diam=pupil.shape[-1],
                local_context_dim=64
            )

            model = SHViT(encoder, decoder)
            return model, pupil
    if args.mode == "test":
        model, pupil = model_ctor()
        # load model weights from the specified checkpoint
        test_pbar = tqdm(
                    total=(500 * 700) // args.batch_size,
                    desc="testing",
                    disable=args.no_tqdm,
                    dynamic_ncols=True,
                    mininterval=args.tqdm_mininterval,
                    leave=True,
                )
        if not args.linear:
            load_checkpoint(path=args.testing_weights_path, model=model,
                            loadoptimizer=False, loadscheduler=False, loadscaler=False)
            model.to(device)
            model.eval()
            evaluate_rmse(model, pupil, build_test_loader(args, distributed=distributed),
                        device, args.precision, pbar=test_pbar, args=args)
            if test_pbar is not None:
                test_pbar.close()
        else:
            model.to(device)
            model.eval()
            print("evaluating rmse")
            evaluate_rmse(model, pupil, build_linear_test_loader(args, distributed=distributed),
                        device, args.precision, pbar=test_pbar, args=args)            
        return

    if args.mode == "klvariance":
        test_pbar = tqdm(
                    total=(500 * 200) // args.batch_size,
                    desc="testing",
                    disable=args.no_tqdm,
                    dynamic_ncols=True,
                    mininterval=args.tqdm_mininterval,
                    leave=True,
                )
        if not args.linear:
            kl_modes_2d = build_kl_modes(args)
            model, pupil = model_ctor()
            load_checkpoint(path=args.testing_weights_path, model=model,
                            loadoptimizer=False, loadscheduler=False, loadscaler=False)
            model.to(device)
            model.eval()
            
            print("evaluating KL modes variance")
            evaluate_klmode_variance(model, pupil, build_test_loader(args, distributed=distributed),
                                     device, args.precision, kl_modes_2d, pbar=test_pbar, args=args)
        else:
            (fullR, CRLB_R), pupil, kl_modes_2d = model_ctor()
            fullR.to(device)
            CRLB_R.to(device)
            fullR.eval()
            CRLB_R.eval()
            print("evaluating KL modes variance")
            evaluate_klmode_variance((fullR, CRLB_R), pupil, build_linear_test_loader(args, distributed=distributed),
                                     device, args.precision, kl_modes_2d, pbar=test_pbar, args=args)
        if test_pbar is not None:
            test_pbar.close()
        return

    if args.mode == "noisetest":
        # load model weights from the specified checkpoint
        test_pbar = tqdm(
                    total=(500 * 200) // args.batch_size,
                    desc="testing",
                    disable=args.no_tqdm,
                    dynamic_ncols=True,
                    mininterval=args.tqdm_mininterval,
                    leave=True,
                )
        if not args.linear:
            model, pupil = model_ctor()
            load_checkpoint(path=args.testing_weights_path, model=model,
                            loadoptimizer=False, loadscheduler=False, loadscaler=False)
            model.to(device)
            model.eval()
            evaluate_rmse_noisetest(model, pupil, build_test_loader(args, distributed=distributed),
                        device, args.precision, pbar=test_pbar, args=args)
        else:
            (fullR, signalR), pupil = model_ctor()
            fullR.to(device)
            signalR.to(device)
            fullR.eval()
            signalR.eval()
            print("evaluating rmse")
            evaluate_rmse_noisetest((fullR, signalR), pupil, build_linear_test_loader(args, distributed=distributed),
                        device, args.precision, pbar=test_pbar, args=args)            
        return


    if args.mode == "lr_range_test":
        if world_size != 1:
            raise ValueError("lr_range_test must be run on exactly 1 GPU.")
        model, pupil = model_ctor()
        model = model.to(device)
        pupil = pupil.to(device)
        if args.unet:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr_min,
                weight_decay=args.weight_decay,
            )
            run_lr_range_test(model, pupil, optimizer, args, device)

        else:
            muon_optimizer, adamw_optimizer, muon_names, adamw_names = build_hybrid_optimizers(model, args)
            run_lr_range_test(model, pupil, (muon_optimizer, adamw_optimizer), args, device)
        return

    if args.mode == "const_lr_sweep":
        if world_size != 1:
            raise ValueError("const_lr_sweep must be run on exactly 1 GPU.")
        run_const_lr_sweep(model_ctor, args, device)
        return
    
    model, pupil = model_ctor()
    model = model.to(device)
    pupil = pupil.to(device)

    if distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    loader = build_loader(args)

    val_loader = build_val_loader(args, distributed=distributed) if args.val_shards is not None else None
    main_process = is_main_process(rank)

    fixed_val_batch = None
    if main_process and val_loader is not None:
        fixed_val_batch = next(iter(val_loader), None)

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.tb_logdir, exist_ok=True)
    writer = SummaryWriter(args.tb_logdir) if is_main_process(rank) else None

    if args.unet:
        _unet = unwrap_model(model).to(dtype=torch.bfloat16)
        cfg = UNetProfilerFlopConfig(train_factor=3.0)
        counter = DensePhaseUNetProfilerFlopCounter(_unet, cfg)
        size = args.nsubaps * 8
        x = torch.randn(args.batch_size, 1, size, size).to(device=device, dtype=torch.bfloat16)
        logger = DensePhaseUNetTensorBoardLogger(model=_unet, writer=writer, x=x, pupil=pupil, cfg=cfg)
    elif args.densevit:
        _densevit = unwrap_model(model)
        cfg = DenseViT5FlopConfig(train_factor=3.0, count_softmax=False)
        counter = DenseViT5FlopCounter(_densevit, cfg)
        size = args.nsubaps * 8
        x = torch.randn(args.batch_size, 1, size, size).to(device=device)
        logger = DenseViT5TensorBoardLogger(model=_densevit, writer=writer, x=x, cfg=cfg)
    else:
        raise NotImplementedError

    muon_optimizer, adamw_optimizer, muon_names, adamw_names = build_hybrid_optimizers(model, args)

    updates_per_epoch = math.ceil(args.steps_per_epoch / args.grad_accum)
    total_updates = math.ceil(updates_per_epoch * args.epochs / args.grad_accum)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        adamw_optimizer, T_max=max(total_updates - args.warmup_steps - args.cooldown_steps, 1), eta_min=1e-6)
    scaler = make_scaler(device, args.precision)
    if main_process:
        if muon_optimizer is not None:
            log_line(f"Muon params: {len(muon_names)}")
        log_line(f"AdamW params: {len(adamw_names)}")
    start_epoch = 0
    global_step = 0  # optimizer-update counter only
    cumulative_flops = 0.0
    resume_path = resolve_resume_path(args) if main_process else None
    resume_path = broadcast_object(resume_path, distributed, src=0)
    if resume_path is not None:
        if args.constant_lr:
            resume_state = load_checkpoint(
                path=resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=None,          # do not use scheduler from checkpoint
                scaler=scaler,
                device=device,
                load_optimizer=True,
                load_scheduler=False,    # skip scheduler restore
                load_scaler=True,
                strict=True,
                reset_global_step=False,
                mainprocess=main_process,
            )
            set_optimizer_lr(optimizer, args.lr)  # override optimizer LR with target LR    
            scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)  # override scheduler with constant LR
        else:
            resume_state = load_checkpoint(
                path=resume_path,
                model=model,
                adamw_optimizer=None if args.no_resume_opt else adamw_optimizer,
                muon_optimizer=None if args.no_resume_opt else muon_optimizer,
                scheduler=None if args.no_resume_opt else scheduler,
                scaler=None if args.no_resume_opt else scaler,
                device=device,
                strict=args.resume_strict or (not args.no_resume_opt),
                mainprocess=main_process,
            )
        if not args.no_resume_opt:
            start_epoch = resume_state["start_epoch"]
            global_step = resume_state["global_step"]
            logger.cumulative_train_flops = resume_state["cumulative_flops"]
            

    if distributed:
        dist.barrier()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        if muon_optimizer is not None:
            zero_optimizers(muon_optimizer, adamw_optimizer)
        else:
            zero_optimizers(adamw_optimizer)


        accum_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        accum_micro_steps = 0
        updates_this_epoch = 0

        pbar = tqdm(
            total=args.steps_per_epoch,
            desc=f"epoch {epoch + 1}/{args.epochs}",
            disable=(not main_process) or args.no_tqdm,
            dynamic_ncols=True,
            mininterval=args.tqdm_mininterval,
            leave=True,
        )

        for step, (frame, phase) in enumerate(loader):
            if step >= args.steps_per_epoch:
                break

            micro_step = step + 1

            frame = frame.to(device, non_blocking=True)
            phase = phase.to(device, non_blocking=True)
            pupil_batch = make_batched_pupil(pupil, frame.shape[0])

            with autocast_context(device, args.precision):
                if args.unet:
                    pred = model(frame, pupil_batch)
                    raw_loss = F.mse_loss(pred, phase)
                    loss = raw_loss / args.grad_accum
                elif args.densevit:
                    pred = model(frame)
                    raw_loss = F.mse_loss(pred, phase)
                    loss = raw_loss / args.grad_accum
                else:
                    phase_sparse, query_idx = model(
                        frame,
                        pupil_batch,
                        phase.shape[-2],
                        phase.shape[-1],
                        num_queries=512,
                        return_sparse=True,
                    )
                    gt_sparse = phase.view(phase.shape[0], -1).gather(1, query_idx)
                    raw_loss = F.mse_loss(phase_sparse, gt_sparse)
                    loss = raw_loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_loss_sum += raw_loss.detach().float()
            accum_micro_steps += 1

            do_update = ((micro_step % args.grad_accum) == 0) or (micro_step == args.steps_per_epoch)

            loss_mean = None

            if do_update:
                if global_step < args.warmup_steps:
                    step_lr = linear_warmup_lr(
                        step_idx=global_step,
                        warmup_steps=args.warmup_steps,
                        lr_start=args.warmup_init_lr,
                        lr_target=args.lr,
                    )
                    if muon_optimizer is not None:
                        set_all_lrs(step_lr, muon_optimizer, adamw_optimizer)
                    else:
                        set_optimizer_lr(adamw_optimizer, step_lr)
                elif global_step > total_updates - args.cooldown_steps:
                    step_lr = linear_cooldown_lr(
                        total_updates=total_updates,
                        global_step=global_step,
                        cooldown_steps=args.cooldown_steps,
                        lr_peak=1e-6,
                        lr_end=0,
                    )
                    if muon_optimizer is not None:  
                        set_all_lrs(step_lr, muon_optimizer, adamw_optimizer)
                    else:
                        set_optimizer_lr(adamw_optimizer, step_lr)
                else:
                    scheduler.step()
                    step_lr = get_lr(adamw_optimizer)
                    if muon_optimizer is not None:
                        set_all_lrs(step_lr, muon_optimizer, adamw_optimizer)


                step_hybrid_optimizers(
                                    model=model,
                                    muon_optimizer=muon_optimizer,
                                    adamw_optimizer=adamw_optimizer,
                                    scaler=scaler,
                                    clip_grad=args.clip_grad,
                                )                

                updates_this_epoch += 1

                train_loss_update = accum_loss_sum / max(1, accum_micro_steps)
                accum_loss_sum.zero_()
                accum_micro_steps = 0

                loss_mean = reduce_mean(train_loss_update, distributed)

                if main_process:
                    if global_step % LOG_SCALARS_EVERY == 0 or global_step == total_updates - 1:
                        writer.add_scalar("train/loss", loss_mean.item(), global_step)
                        writer.add_scalar("train/lr", step_lr, global_step)
                        logger.log_step(global_step)
                        petaflop_days = flops_to_pfd(logger.cumulative_train_flops)  
                        writer.add_scalar("compute/petaflop_days", petaflop_days, global_step)
                        writer.add_scalar("train/loss_vs_compute", loss_mean.item(), petaflop_days)
                        free_mem, total_mem = torch.cuda.mem_get_info()
                        writer.add_scalar("train/memory_gb", free_mem / 1e9, global_step )

                    if global_step % LOG_HIST_EVERY == 0 or global_step == total_updates - 1:
                        log_model_histograms(writer, model, global_step)
                        

                global_step += 1

            if main_process:
                if do_update and loss_mean is not None:
                    pbar.set_postfix(
                        upd=f"{global_step}",
                        loss=f"{loss_mean.item():.4e}",
                        lr=f"{step_lr:.2e}",
                        refresh=False,
                    )
                pbar.update(1)

            if not do_update:
                continue

            do_fig = (args.val_shards is not None) and (global_step % LOG_FIG_EVERY == 0 or global_step == 1)                 

            if do_fig:
                if distributed:
                    dist.barrier()
                if main_process:
                    log_validation_figure_from_batch(
                        writer=writer,
                        model=model,
                        pupil=pupil,
                        batch=fixed_val_batch,
                        device=device,
                        global_step=global_step,
                        args=args                    )
            writer.flush()
            if distributed:
                    dist.barrier()

        dt = time.time() - t0
        if main_process:
            pbar.close()
            print(f"finished epoch {epoch + 1} in {dt:.1f}s", flush=True)
            print(f"Running Validation for epoch {epoch + 1}...", flush=True)

        if val_loader is not None:
            if distributed:
                dist.barrier()
            val_pbar = None
            if main_process:
                val_pbar = tqdm(
                    total=(500 * 700) // args.val_batch_size,
                    desc=f"val {epoch + 1}/{args.epochs}",
                    disable=args.no_tqdm,
                    dynamic_ncols=True,
                    mininterval=args.tqdm_mininterval,
                    leave=True,
                )

            valstats = evaluate_small(
                model=model,
                pupil=pupil,
                valloader=val_loader,
                device=device,
                pbar=val_pbar,
                main_process=main_process,
                distributed=distributed,
                args=args
                )
            if main_process:
                if val_pbar is not None:
                    val_pbar.close()
                writer.add_scalar("val/val_loss", valstats["val_loss"], global_step)
                log_line(
                    f"[val] epoch={epoch + 1} "
                    f"update_step={global_step} "
                    f"val_loss={valstats['val_loss']:.6f}"
                )
            if distributed:
                dist.barrier()

        if (epoch + 1) % args.save_every == 0:
            if main_process:
                ckpt = os.path.join(args.outdir, f"epoch-{epoch:04d}.pt")
                save_checkpoint(ckpt, model, muon_optimizer, adamw_optimizer, scheduler, scaler,
                                epoch + 1, global_step, logger.cumulative_train_flops)
            if distributed:
                dist.barrier()
                
    if writer is not None:
        writer.close()
    cleanup_distributed(distributed)
