# src/ultimate_project/data/decoding.py
import numpy as np
import torch
import io

def decode_sample_nosignal(sample, transform=None):
    frame = np.load(io.BytesIO(sample["frame.npy"])).astype(np.float32, copy=False)
    phase = np.load(io.BytesIO(sample["phase.npy"])).astype(np.float32, copy=False)

    frame = torch.from_numpy(frame)
    phase = torch.from_numpy(phase)

    if frame.ndim == 2:
        frame = frame.unsqueeze(0)
    if phase.ndim == 2:
        phase = phase.unsqueeze(0)

    out = (frame.contiguous(), phase.contiguous())
    if transform is not None:
        out = transform(out)
    return out

def decode_sample(sample, transform=None):
    frame = np.load(io.BytesIO(sample["frame.npy"])).astype(np.float32, copy=False)
    signal_frame = np.load(io.BytesIO(sample["signal_frame.npy"])).astype(np.float32, copy=False)
    phase = np.load(io.BytesIO(sample["phase.npy"])).astype(np.float32, copy=False)

    frame = torch.from_numpy(frame)
    signal_frame = torch.from_numpy(signal_frame)
    phase = torch.from_numpy(phase)

    if frame.ndim == 2:
        frame = frame.unsqueeze(0)
    if signal_frame.ndim == 2:
        signal_frame = signal_frame.unsqueeze(0)
    if phase.ndim == 2:
        phase = phase.unsqueeze(0)

    out = (frame.contiguous(), signal_frame.contiguous(), phase.contiguous())
    if transform is not None:
        out = transform(out)
    return out