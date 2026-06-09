# src/ultimate_project/models/linear.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import matplotlib.pyplot as plt
import tqdm.auto as tqdm
import webdataset as wds
import io

from scipy.special import kv, gamma
from scipy.spatial.distance import cdist
from functools import partial
from torchvision.transforms import Resize, InterpolationMode
from typing import Union, List, Tuple

def extract_subapertures(nSubaps, full_frames):
    """
    Args:
        full_frames (Tensor): [B, nSubaps*H, nSubaps*W]

    Returns:
        Tensor: [B, N_sa, H, W]
    """
    B, FH, FW = full_frames.shape
    H, W = (FH // nSubaps, FW // nSubaps)

    subaps = (
        full_frames.view(B, nSubaps, H, nSubaps, W)
        .permute(0, 1, 3, 2, 4)
        .reshape(B, nSubaps**2,  H,  W)
    )
    return subaps.squeeze()

@torch.no_grad()
def distance_matrix(mask, pixel_size_meters=7.92223/320, device="cuda"):
    """
    outputs the [active pixels, active pixels] shape distance matrix for calculation of
    the von Karman covariance.
    """
    pixel_size_meters = torch.tensor(pixel_size_meters, dtype=torch.bfloat16)
    mask = torch.tensor(mask, device=device, dtype=torch.bfloat16).unsqueeze(0)
    coordinates = torch.nonzero(mask) * pixel_size_meters
    print(coordinates.dtype)
    r = torch.cdist(coordinates, coordinates)
    return r


@torch.no_grad()
def cov_matrix(r, r0, L0, device='cuda'):
    """
    Memory-efficient PyTorch implementation of Von Karman covariance matrix.
    Accepts `r` as a PyTorch tensor on the specified device.
    """
    # 1. Pre-calculate scalar constants completely on the CPU as standard floats
    # This prevents creating any dummy scalar tensors in the GPU loop.
    gamma_11_6 = gamma(11/6)
    gamma_6_5  = gamma(6/5)
    
    constant = ((L0 / r0)**(5/3) *
                (gamma_11_6 / (2**(5/6) * math.pi**(8/3))) *
                ((24/5) * gamma_6_5)**(5/6))
    
    variance = constant * (2**(-1/6)) * gamma(5/6)

    # 2. Avoid creating a mask array for zero checks; handle with inline clamping
    # Modifying in-place or clamping prevents creating temporary boolean mask tensors
    r = torch.clamp(r, min=1e-12)

    # 3. Calculate 'arg' element-wise directly in a new tensor
    arg = (2 * math.pi / L0) * r.to(device=device, dtype=torch.float32)

    # 4. Handle Bessel function calculation
    # Because scipy doesn't run on GPU, we push arg to CPU, compute kv, and pull back.
    # To keep memory footprint low, we immediately delete the CPU tensor references.
    arg_cpu = arg.to(device="cpu", dtype=torch.float32).numpy()
    kv_output = kv(5/6, arg_cpu)
    kv_tensor = torch.from_numpy(kv_output).to(device=device, dtype=torch.float32)
    
    del kv_output, arg_cpu # Free host memory immediately

    # 5. Compute final covariance using memory-efficient in-place operations
    # Rather than creating separate intermediary matrices for arg**(5/6),
    # we reuse the existing tensors to accumulate the calculation.
    cov = arg.pow_(5/6)            # In-place power optimization 
    cov.mul_(kv_tensor)            # In-place multiply: cov = arg**(5/6) * kv
    cov.mul_(constant)             # In-place multiply: cov = constant * cov

    # 6. Apply variance baseline threshold where r was practically zero
    cov = torch.where(r < 1e-10, variance, cov)
    
    return cov

def calculate_average_frame(loader):
    """
    Computes the elementwise average frame of the dataset from the test loader.
    
    Args:
        loader: WebLoader yielding batches of (frame, phase) tuples,
                where frame has shape (B, C, H, W).
                
    Returns:
        torch.Tensor: The elementwise average frame of shape (C, H, W).
    """
    total_sum = None
    total_samples = 0
    
    for batch_frames, _, _ in loader:
        # Determine the size of the current batch (handles partial/last batches)
        batch_size = batch_frames.size(0)
        
        # Sum across the batch dimension (dim=0) to collapse shape from (B, C, H, W) to (C, H, W)
        sum_batch = batch_frames.sum(dim=0)
        
        if total_sum is None:
            total_sum = sum_batch.clone().detach().float()
        else:
            total_sum += sum_batch.to(total_sum.device)
            
        total_samples += batch_size
        
    if total_samples == 0:
        raise ValueError("The loader did not return any samples.")
        
    # Calculate the average by dividing the accumulated sum by total samples seen
    average_frame = total_sum / total_samples
    return average_frame

class SHWFSModalMAPLiveReconstructor(nn.Module):
    def __init__(self, loader, kl_modes, variances, wfs, mask, signal=False):
        """
        Args:
            kl_modes (Tensor): [num_modes, N, N] continuous spatial KL modes.
            variances (Tensor): [num_modes] prior variance (eigenvalues) for each mode.
            wfs (SHWFSMatchedFilter): Initialized wfs slope calculator.
            mask (Tensor): [N, N] boolean mask of the padded pupil grid.
            signal (float): wether to evaluate signal frames or full frames
        """
        super().__init__()
        self.signal = signal
        self.device = kl_modes.device
        self.kl_cropped = None
        self.loader = loader
        
        # Buffers
        self.register_buffer("kl_modes", kl_modes)
        self.register_buffer("variances", variances)
        self.register_buffer("mask_padded", mask)
        
        self.wfs = wfs
        self.num_modes = kl_modes.shape[0]
        self.N_grid_padded = kl_modes.shape[-1]
        
        # Precompute interaction and reconstruction matrices        
        self.D = self._compute_interaction_matrix()  # [2 * N_valid, num_modes]
        
        # Static prior inverse
        self.inv_Ca = torch.diag(1.0 / (variances + 1e-12))

    def _compute_interaction_matrix(self):
        """
        Computes the geometric interaction matrix mapping KL coefficients
        to the subaperture slopes using Weighted Least Squares (WLS) in a 
        memory-efficient chunked manner.
        """
        # Crop to active pupil grid
        N_grid = 320
        padding = self.N_grid_padded - N_grid
        self.kl_cropped = self.kl_modes[:, padding // 2 : padding // 2 + N_grid,
                                        padding // 2 : padding // 2 + N_grid]
        A = self.kl_cropped[:self.num_modes].reshape(self.num_modes, -1).T
        MAX_SAMPLES = 20000  
        N_valid = self.wfs.subap_mask.sum().item()
        
        gathered_outputs = torch.zeros((self.num_modes, MAX_SAMPLES), device=self.device)
        gathered_slopes = torch.zeros((MAX_SAMPLES, N_valid, 2), device=self.device)
        gathered_vars = torch.zeros((MAX_SAMPLES, N_valid, 2), device=self.device)
        total_samples_processed = 0
        
        with torch.no_grad():
            for frame, signal_frame, gt in self.loader:
                batch_size = frame.shape[0]
                if self.signal:
                    frame_wfs = signal_frame.squeeze(1).to(self.device) if signal_frame.ndim == 4 else signal_frame.to(self.device)
                else:
                    frame_wfs = frame.squeeze(1).to(self.device) if frame.ndim == 4 else frame.to(self.device)
                
                B = gt.to(self.device).reshape(batch_size, -1).T
                solution = torch.linalg.lstsq(A, B).solution
                s = self.wfs(frame_wfs, return_shift=True)
                
                # Compute analytical covariance for this batch to extract weights
                if self.signal:
                    cov_active = self.compute_centroid_noise_covariance_CRLB(frame_wfs)
                else:
                    cov_active = self.compute_centroid_noise_covariance_CRLB(frame_wfs) # use only CRLB

                var_x = cov_active[:, :, 0, 0] # [B, N_valid]
                var_y = cov_active[:, :, 1, 1] # [B, N_valid]
                batch_vars = torch.stack([var_x, var_y], dim=-1) # [B, N_valid, 2]
                
                if total_samples_processed + batch_size >= MAX_SAMPLES:
                    remaining_needed = MAX_SAMPLES - total_samples_processed
                    gathered_outputs[:, total_samples_processed:] = solution[:, :remaining_needed]
                    gathered_slopes[total_samples_processed:, :, :] = s[:remaining_needed, :, :]
                    gathered_vars[total_samples_processed:, :, :] = batch_vars[:remaining_needed, :, :]
                    total_samples_processed += remaining_needed
                    break
                else:
                    end_idx = total_samples_processed + batch_size
                    gathered_outputs[:, total_samples_processed:end_idx] = solution
                    gathered_slopes[total_samples_processed:end_idx, :, :] = s
                    gathered_vars[total_samples_processed:end_idx, :, :] = batch_vars
                    total_samples_processed += batch_size
            print(f"Processed calibration samples: {total_samples_processed}")
            
        # Reorder into flat [MAX_SAMPLES, 2 * N_valid]
        s_reordered = gathered_slopes.permute(0, 2, 1).reshape(MAX_SAMPLES, -1)
        vars_reordered = gathered_vars.permute(0, 2, 1).reshape(MAX_SAMPLES, -1)
        
        # Weight for each measurement k and slope index i is W[k, i] = 1 / var[k, i]
        W = 1.0 / (vars_reordered + 1e-12)  # [MAX_SAMPLES, 2 * N_valid]
        
        A_coefs = gathered_outputs          # [num_modes, MAX_SAMPLES]
        N_slopes = 2 * N_valid
        
        W_T = W.t()             # [N_slopes, MAX_SAMPLES]
        S_T = s_reordered.t()   # [N_slopes, MAX_SAMPLES]
        
        # --- Memory-Efficient Chunked WLS ---
        D_list = []
        slope_chunk_size = 32  # Adjustable;
        
        for start_idx in range(0, N_slopes, slope_chunk_size):
            end_idx = min(start_idx + slope_chunk_size, N_slopes)
            chunk_len = end_idx - start_idx
            
            # Extract slices for the current chunk
            W_T_chunk = W_T[start_idx:end_idx]  # [chunk_len, MAX_SAMPLES]
            S_T_chunk = S_T[start_idx:end_idx]  # [chunk_len, MAX_SAMPLES]
            
            # A_weighted is W_i * A for each subaperture row i in the chunk
            # Shape: [chunk_len, num_modes, MAX_SAMPLES] -> maximum size is 128 * 700 * 20000 (~7.1 MB)
            A_weighted_chunk = A_coefs.unsqueeze(0) * W_T_chunk.unsqueeze(1)
            
            # Compute M_denom: sum_k (W_ik * a_k * a_k^T) 
            # torch.matmul automatically broadcasts A_coefs.t() [MAX_SAMPLES, num_modes] 
            # across the chunk dimension of A_weighted_chunk.
            # Shape: [chunk_len, num_modes, num_modes]
            M_denom_chunk = torch.matmul(A_weighted_chunk, A_coefs.t())
            
            # Add slight regularization to the diagonal of M_denom to ensure numerical stability
            eye_reg = torch.eye(self.num_modes, device=self.device).unsqueeze(0) * 1e-6
            M_denom_chunk = M_denom_chunk + eye_reg
            
            # Compute M_num: sum_k (W_ik * s_ik * a_k) -> Shape: [chunk_len, num_modes, 1]
            M_num_chunk = torch.matmul(A_weighted_chunk, S_T_chunk.unsqueeze(-1))
            
            # Solve for this chunk: D_i^T = M_denom_i^-1 M_num_i -> Shape: [chunk_len, num_modes]
            D_chunk = torch.linalg.solve(M_denom_chunk, M_num_chunk).squeeze(-1)
            D_list.append(D_chunk)
            
        # Concatenate results along the slope axis
        self.D = torch.cat(D_list, dim=0)  # Shape [2 * N_valid, num_modes]
        return self.D

    def compute_centroid_noise_covariance_CRLB(self, full_frames):
        """
        Computes the analytical centroiding error covariance matrix [dx, dy] 
        for ONLY the active subapertures in the current batch.
        """
        B = full_frames.shape[0]

        # 1. Extract subapertures and immediately slice ONLY the active ones
        I_meas_all = self.wfs.extract_subapertures(full_frames).flatten(2)
        I_meas = I_meas_all[:, self.wfs.subap_mask, :]  # [B, N_valid, Npix]

        # 2. Compute total flux per active subaperture: [B, N_valid, 1]
        Np = I_meas.sum(dim=-1, keepdim=True).clamp_min(1.0)

        # 3. Slice the static reference arrays to match active subapertures
        I_ref_active = self.wfs.I_ref[self.wfs.subap_mask]  # [N_valid, Npix]
        Q_active = self.wfs.Q[self.wfs.subap_mask]          # [N_valid, Npix, 2]

        # 4. Compute unscaled inverse noise covariance per pixel: [B, N_valid, Npix]
        N_inv = 1.0 / (Np * I_ref_active.unsqueeze(0) + self.wfs.sigma_r2)

        # 5. Compute unscaled Fisher matrix (lhs): [B, N_valid, 2, 2]
        lhs = torch.einsum("sni,bsn,snj->bsij", Q_active, N_inv, Q_active)

        # # 6. Add small regularization to ensure invertibility
        # eye = torch.eye(2, device=self.device, dtype=torch.float32).view(1, 1, 2, 2)
        # lhs_reg = lhs + 1e-6 * eye

        # 7. Invert the Fisher matrix and scale by 1 / Np^2 to get true physical covariance
        cov_active = torch.linalg.inv(lhs) / (Np.unsqueeze(-1) ** 2)  # [B, N_valid, 2, 2]

        return cov_active

    def compute_centroid_noise_covariance(self, full_frames):
        """
        Computes the analytical error covariance matrix [dx, dy] specifically
        for the thresholded WCoG estimator using the delta method, leveraging
        the precalculated slope response coefficient (gamma_s) from the WFS.
        """
        B = full_frames.shape[0]

        # Extract active subapertures [B, N_valid, Npix]
        I_meas_all = self.wfs.extract_subapertures(full_frames).flatten(2)
        I_meas = I_meas_all[:, self.wfs.subap_mask, :]  

        # Total flux per active subaperture
        Np = I_meas.sum(dim=-1, keepdim=True).clamp_min(1.0) # [B, N_valid, 1]

        # Weighting template (w) and coordinate grids (x, y)
        w = self.wfs.I_ref[self.wfs.subap_mask]  # [N_valid, Npix]
        x = self.wfs.grid_x                      # [Npix]
        y = self.wfs.grid_y                      # [Npix]

        # 1. Compute pixel-wise variance: sigma_k^2 = Np * I_ref_k + sigma_ron^2
        # Smooth expected profile is used to avoid noise-on-noise propagation
        sigma2 = Np * w.unsqueeze(0) + self.wfs.sigma_r2

        # 2. Compute numerator covariance: Sum_k w_k^2 * sigma_k^2 * r_k * r_k^T
        w2_sigma2 = (w.unsqueeze(0) ** 2) * sigma2 # [B, N_valid, Npix]
        
        cov_N_xx = (w2_sigma2 * (x**2).view(1, 1, -1)).sum(dim=-1) # [B, N_valid]
        cov_N_yy = (w2_sigma2 * (y**2).view(1, 1, -1)).sum(dim=-1) # [B, N_valid]
        cov_N_xy = (w2_sigma2 * (x*y).view(1, 1, -1)).sum(dim=-1)  # [B, N_valid]

        # 3. Dynamic Denominator: D = Sum_k w_k * I_thresholded_k
        # Re-evaluating the actual online thresholding mirrors the dynamic signal
        # loss due to clipping, scintillation, or edge obstructions.
        bg = I_meas_all[:, :, self.wfs.border_mask_flat].mean(dim=-1, keepdim=True)
        bg_active = bg[:, self.wfs.subap_mask, :]
        I_sub = I_meas - bg_active

        thresh_noise = self.wfs.threshold_sigma * self.wfs.sigma_ron
        thresh_peak = self.wfs.threshold_fraction * I_sub.max(dim=-1, keepdim=True)[0]
        thresh = torch.clamp(thresh_noise + thresh_peak, min=0.0)
        I_thresh = torch.clamp(I_sub - thresh, min=0.0)

        D = (w.unsqueeze(0) * I_thresh).sum(dim=-1) # [B, N_valid]
        D2 = D.clamp_min(1e-12) ** 2

        # 4. Retrieve the precalculated slope response coefficient (gamma_s)
        # self.wfs.gamma_s shape is [1, N_sa, 2]
        gamma_s_active = self.wfs.gamma_s[0, self.wfs.subap_mask, :]  # [N_valid, 2]
        gamma_sx = gamma_s_active[:, 0].unsqueeze(0) # [1, N_valid]
        gamma_sy = gamma_s_active[:, 1].unsqueeze(0) # [1, N_valid]

        # 5. Assemble the physical unbiased covariance matrix [B, N_valid, 2, 2]
        cov_active = torch.zeros((B, gamma_s_active.shape[0], 2, 2), device=self.device)
        
        cov_active[:, :, 0, 0] = cov_N_xx / (D2 * (gamma_sx ** 2))
        cov_active[:, :, 1, 1] = cov_N_yy / (D2 * (gamma_sy ** 2))
        cov_active[:, :, 0, 1] = cov_N_xy / (D2 * (gamma_sx * gamma_sy))
        cov_active[:, :, 1, 0] = cov_active[:, :, 0, 1]

        return cov_active

        
    def reconstruct_coefficients(self, full_frames, s):
        """
        Vectorized batch solver replacing the dynamic frame-by-frame loop.
        """
        # 1. Compute dynamic centroiding error covariances
        if self.signal:
            cov_active = self.compute_centroid_noise_covariance_CRLB(full_frames)
        else:
            cov_active = self.compute_centroid_noise_covariance_CRLB(full_frames)  # [B, N_valid, 2, 2] use only CRLB
        var_x = cov_active[:, :, 0, 0]  # [B, N_valid]
        var_y = cov_active[:, :, 1, 1]  # [B, N_valid]
        
        # 2. Diagonal entries of C_eta: [B, 2 * N_valid]
        C_eta_diag = torch.cat([var_x, var_y], dim=1)
        inv_C_eta_diag = 1.0 / (C_eta_diag + 1e-12)  # Inverse noise variances#torch.ones_like(C_eta_diag, device=C_eta_diag.device)#
        
        # 3. Vectorized LHS computation: D^T C_eta^-1 D + C_a^-1
        # D_weighted shape: [B, 2 * N_valid, num_modes]
        D_weighted = inv_C_eta_diag.unsqueeze(-1) * self.D.unsqueeze(0)
        
        # LHS_batch shape: [B, num_modes, num_modes]
        LHS_batch = torch.matmul(self.D.t().unsqueeze(0), D_weighted) + self.inv_Ca.unsqueeze(0)
        #LHS = torch.matmul(self.D.t(), self.D)
        #LHS_batch = LHS.unsqueeze(0).expand(s.size(0), -1, -1)
        # 4. Vectorized RHS computation: D^T C_eta^-1 s
        # RHS_batch shape: [B, num_modes, 1]
        RHS_batch = torch.matmul(self.D.t().unsqueeze(0), (inv_C_eta_diag * s).unsqueeze(-1))
        #RHS_batch = torch.matmul(self.D.t().unsqueeze(0), s.unsqueeze(-1))
        # 5. Batch solve for the modal coefficients: [B, num_modes]
        a_coefs = torch.linalg.solve(LHS_batch, RHS_batch).squeeze(-1)
        return a_coefs
        

    def reconstruct_phase(self, a_coefs):
        """
        Projects reconstructed modal coefficients back to a 2D spatial phase grid.
        """
        return torch.tensordot(a_coefs, self.kl_cropped, dims=([1], [0]))

    def reconstruct_phase_opd(self, a_coefs):
        """
        Projects reconstructed modal coefficients to a 2D spatial phase grid.
        """
        # Reconstruct phase in radians at WFS wavelength
        phase_rad = torch.tensordot(a_coefs, self.kl_cropped, dims=([1], [0]))
        
        return phase_rad


    def forward(self, full_frames):
        if full_frames.ndim == 4:
            full_frames = full_frames.squeeze(1)
            
        s = self.wfs(full_frames, return_shift=True)
        B = s.shape[0]
        s_reordered = s.permute(0, 2, 1).reshape(B, -1)
        
        # Reconstruct coefficients
        a_coefs = self.reconstruct_coefficients(full_frames, s_reordered)
        
        # Reconstruct phase in OPD [microns]
        phase_rec_opd = self.reconstruct_phase_opd(a_coefs)
        
        return a_coefs, phase_rec_opd

class SHWFSWeightedCentroid(nn.Module):
    def __init__(self, ref_templates, sigma_ron, subap_mask=None, device=None,
                 threshold_sigma=3.0, threshold_fraction=0.05):
        """
        Args:
            ref_templates (Tensor): [N_sa, H, W]
                Reference spot template for each subaperture.
            sigma_ron (float):
                RMS readout noise in electrons (or in same units as images).
            subap_mask (Tensor, optional): [N_sa] boolean mask of active subapertures.
            device: torch device or None.
            threshold_sigma (float): 
                Multiplier for the readout noise threshold (T_noise = threshold_sigma * sigma_ron).
            threshold_fraction (float): 
                Fraction of local peak intensity to enforce as a secondary threshold.
        """
        super().__init__()

        if device is None:
            device = ref_templates.device

        ref_templates = ref_templates.to(device=device, dtype=torch.float32)

        self.device = device
        self.N_sa, self.H, self.W = ref_templates.shape
        self.sigma_ron = float(sigma_ron)
        self.sigma_r2 = self.sigma_ron ** 2
        
        # Threshold hyperparameters
        self.threshold_sigma = float(threshold_sigma)
        self.threshold_fraction = float(threshold_fraction)

        if subap_mask is not None:
            subap_mask = torch.as_tensor(subap_mask, device=device, dtype=torch.bool)
        else:
            subap_mask = ref_templates.sum(dim=(1, 2)) > 0
        self.register_buffer("subap_mask", subap_mask)

        # Normalize each reference template to unit flux
        ref_flux = ref_templates.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        ref_norm = ref_templates / ref_flux

        # Matched-filter model uses derivatives of the normalized reference
        dy, dx = torch.gradient(ref_norm, dim=(1, 2))

        # Store as buffers so they move with .to() / .cuda()
        self.register_buffer("I_ref", ref_norm.flatten(1))  # [N_sa, Npix]
        self.register_buffer("Q", torch.stack([-dx.flatten(1), -dy.flatten(1)], dim=-1))

        # Ensure perfect square tiled SHWFS layout
        self.n_side = round(math.sqrt(self.N_sa))
        if self.n_side * self.n_side != self.N_sa:
            raise ValueError(
                "ref_templates.shape[0] must be a perfect square "
                "if full_frames is a regular tiled SHWFS image."
            )

        # Normalize reference templates to unit flux for spatial weighting
        ref_flux = ref_templates.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        ref_norm = ref_templates / ref_flux
        self.register_buffer("I_ref", ref_norm.flatten(1))  # [N_sa, Npix]

        # Border mask definition to dynamically estimate local background
        border_mask = torch.ones((self.H, self.W), dtype=torch.bool, device=device)
        border_mask[1:-1, 1:-1] = False
        self.register_buffer("border_mask_flat", border_mask.flatten())  # [Npix]

        # local coordinate grid inside subapertures
        x = torch.arange(self.W, device=device, dtype=torch.float32)
        y = torch.arange(self.H, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer("grid_x", grid_x.flatten())  # [Npix]
        self.register_buffer("grid_y", grid_y.flatten())  # [Npix]

        # Local centroid origin
        self.register_buffer(
            "subap_center",
            torch.tensor(
                [(self.W - 1) / 2.0, (self.H - 1) / 2.0],
                device=device,
                dtype=torch.float32,
            ).view(1, 1, 2)
        )

        # Absolute top-left origin of each subaperture in full-frame coordinate layout
        x0 = torch.arange(self.n_side, device=device) * self.W
        y0 = torch.arange(self.n_side, device=device) * self.H
        gy, gx = torch.meshgrid(y0, x0, indexing="ij")
        self.register_buffer(
            "subap_origins",
            torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1).to(torch.float32)
        )  # [N_sa, 2] in (x, y)

        # # Numerator of gamma_s: Sum_k w_k * r_k * grad(I_ref)_k
        # # Denominator of gamma_s: Sum_k w_k^2
        # w = self.I_ref  # [N_sa, Npix]
        # x = self.grid_x  # [Npix]
        # y = self.grid_y  # [Npix]
        
        # # grad_w represents [-dx, -dy] (derived from self.Q)
        # # Note: self.Q stores [-dx, -dy]
        # gamma_denom = (w ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        # gamma_num_x = (w * x.view(1, -1) * self.Q[:, :, 0]).sum(dim=-1, keepdim=True)
        # gamma_num_y = (w * y.view(1, -1) * self.Q[:, :, 1]).sum(dim=-1, keepdim=True)
        
        # gamma_sx = (gamma_num_x / gamma_denom).view(1, -1, 1) # [1, N_sa, 1]
        # gamma_sy = (gamma_num_y / gamma_denom).view(1, -1, 1) # [1, N_sa, 1]
        self.register_buffer("gamma_s", torch.ones(1, self.N_sa, 2, device=device))
        # self.register_buffer("gamma_s", torch.cat([gamma_sx, gamma_sy], dim=-1)) # [1, N_sa, 2]

    
    def extract_subapertures(self, full_frames):
        """
        Reshapes tiled SHWFS images into individual subaperture images.
        """
        B, FH, FW = full_frames.shape
        expected_H = self.n_side * self.H
        expected_W = self.n_side * self.W

        if FH != expected_H or FW != expected_W:
            raise ValueError(
                f"Expected full_frames shape [B, {expected_H}, {expected_W}], "
                f"got [B, {FH}, {FW}]"
            )

        subaps = (
            full_frames.view(B, self.n_side, self.H, self.n_side, self.W)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, self.N_sa, self.H, self.W)
        )
        return subaps

    def plot_first_frame_centroids(self, full_frames, figsize=(8, 8), absolute=False,
                                   title="SHWFS subapertures with background-aware WCoG centroids"):
        """
        Overlays calculated WCoG centroids over the first frame of a batch.
        """
        if full_frames.ndim != 3:
            raise ValueError("full_frames must have shape [B, Frame_H, Frame_W]")

        frame0 = full_frames[:1].to(device=self.device, dtype=torch.float32)
        subaps = self.extract_subapertures(frame0)[0]

        tiled = (
            subaps.view(self.n_side, self.n_side, self.H, self.W)
            .permute(0, 2, 1, 3)
            .reshape(self.n_side * self.H, self.n_side * self.W)
        )

        centroids = self.forward(frame0, return_shift=False, absolute=absolute)[0]
        if not absolute:
            centroids = centroids + self.subap_origins

        tiled_np = tiled.detach().cpu().numpy()
        centroids_np = centroids.detach().cpu().numpy()

        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(tiled_np, cmap="gray", origin="upper")

        for k in range(1, self.n_side):
            ax.axhline(k * self.H - 0.5, color="cyan", lw=0.1, alpha=0.7)
            ax.axvline(k * self.W - 0.5, color="cyan", lw=0.1, alpha=0.7)

        valid_mask_np = self.subap_mask.cpu().numpy()
        ax.plot(
            centroids_np[valid_mask_np, 0],   
            centroids_np[valid_mask_np, 1],   
            linestyle="none",
            marker="o",
            markerfacecolor='none', 
            markeredgecolor='red',
            markersize=4, 
        )

        ax.set_title(title)
        ax.set_xlabel("x [pixels]")
        ax.set_ylabel("y [pixels]")
        ax.set_aspect("equal")
        plt.tight_layout()

        return fig, ax

    def forward(self, full_frames, return_shift=False, absolute=False):
        """
        Performs background-aware weighted center of gravity (WCoG) centroiding.

        Args:
            full_frames (Tensor): [B, n_side*H, n_side*W]
            return_shift (bool):
                If True, return only the estimated displacement [dx, dy].
            absolute (bool):
                If True, return centroid coordinates in full-frame coordinates.
                Otherwise return centroid coordinates local to each subaperture.

        Returns:
            Tensor: [B, N_sa, 2]
                - if return_shift=False, returns centroids (x, y)
                - if return_shift=True, returns shifts (dx, dy)
        """
        full_frames = full_frames.to(device=self.device, dtype=torch.float32)
        B = full_frames.shape[0]

        # Extract and flatten subaperture pixels to [B, N_sa, Npix]
        I_meas = self.extract_subapertures(full_frames).flatten(2)

        # 1. Background Estimation (mean value of boundary/border pixels)
        # Slices [B, N_sa, N_border_pixels] and reduces to [B, N_sa, 1]
        bg = I_meas[:, :, self.border_mask_flat].mean(dim=-1, keepdim=True)
        I_sub = I_meas - bg

        # 2. Thresholding calculation
        # Noise-based floor
        thresh_noise = self.threshold_sigma * self.sigma_ron
        # Local peak-based floor
        thresh_peak = self.threshold_fraction * I_sub.max(dim=-1, keepdim=True)[0]
        # Combined floor
        thresh = torch.clamp(thresh_noise + thresh_peak, min=0.0)
        I_thresh = torch.clamp(I_sub - thresh, min=0.0)

        # 3. Spatial Weighting (multiplying by unit reference templates)
        I_weighted = I_thresh * self.I_ref.unsqueeze(0)  # [B, N_sa, Npix]

        # Compute total weighted mass
        total_weight = I_weighted.sum(dim=-1, keepdim=True).clamp_min(1e-12) # [B, N_sa, 1]

        # 4. Center of Gravity calculation
        cx = (I_weighted * self.grid_x.view(1, 1, -1)).sum(dim=-1, keepdim=True) / total_weight
        cy = (I_weighted * self.grid_y.view(1, 1, -1)).sum(dim=-1, keepdim=True) / total_weight
        centroids = torch.cat([cx, cy], dim=-1)  # [B, N_sa, 2]

        # Local displacement calculation
        shift = centroids - self.subap_center
        
        # Unbias the shifts using the slope response coefficient
        shift = shift / self.gamma_s
        
        shift = shift * self.subap_mask.view(1, -1, 1)  # Mask out inactive subapertures
        if return_shift:
            return shift[:, self.subap_mask, :]

        # Final local centroids coordinates
        centroids = self.subap_center + shift

        # If full-frame layout coordinates are requested
        if absolute:
            centroids = centroids + self.subap_origins.unsqueeze(0)

        return centroids
