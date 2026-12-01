"""WebDataset sample decoders for 2-field and 3-field SHWFS shards."""

from __future__ import annotations

import io
from typing import Any, Callable, Mapping, Optional, Tuple

import numpy as np
import torch


def _decode_npy_field(raw_bytes: bytes) -> torch.Tensor:
    """Decode a serialized .npy payload to a contiguous float32 [1, H, W] tensor."""
    arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False).astype(np.float32, copy=False)
    tensor = torch.from_numpy(arr)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    return tensor.contiguous()


def decode_pair(
    sample: Mapping[str, Any],
    transform: Optional[Callable[[Tuple[torch.Tensor, ...]], Tuple[torch.Tensor, ...]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode ``(frame, phase)`` from a 2-field or 3-field WebDataset sample.

    Any ``signal_frame.npy`` field present in 3-field shards is ignored.
    """
    if "frame.npy" not in sample:
        raise ValueError("Sample is missing required 'frame.npy' field.")
    if "phase.npy" not in sample:
        raise ValueError("Sample is missing required 'phase.npy' field.")

    frame = _decode_npy_field(sample["frame.npy"])
    phase = _decode_npy_field(sample["phase.npy"])
    out: Tuple[torch.Tensor, ...] = (frame, phase)
    if transform is not None:
        out = transform(out)
    return out  # type: ignore[return-value]


def decode_triplet(
    sample: Mapping[str, Any],
    transform: Optional[Callable[[Tuple[torch.Tensor, ...]], Tuple[torch.Tensor, ...]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode ``(frame, signal_frame, phase)`` for noise-decomposition evaluation."""
    if "signal_frame.npy" not in sample:
        raise ValueError(
            "signal_frame.npy is required for noisetest evaluation, "
            "but this shard sample does not contain 'signal_frame.npy'."
        )
    if "frame.npy" not in sample:
        raise ValueError("Sample is missing required 'frame.npy' field.")
    if "phase.npy" not in sample:
        raise ValueError("Sample is missing required 'phase.npy' field.")

    frame = _decode_npy_field(sample["frame.npy"])
    signal_frame = _decode_npy_field(sample["signal_frame.npy"])
    phase = _decode_npy_field(sample["phase.npy"])
    out: Tuple[torch.Tensor, ...] = (frame, signal_frame, phase)
    if transform is not None:
        out = transform(out)
    return out  # type: ignore[return-value]
