"""WebDataset data loader builders with explicit DatasetStats injection."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Optional, Sequence, Union

import torch
import webdataset as wds

from ultimate_project.data.decoding import decode_pair, decode_triplet
from ultimate_project.data.stats import WAVELENGTH_UM, DatasetStats
from ultimate_project.data.transforms import (
    PhaseRadToMicrons,
    StandardizeFrame,
    TupleTransform,
)

ShardInput = Union[str, Path, Sequence[Union[str, Path]]]


def _normalize_shards(shards: ShardInput) -> Union[str, list[str]]:
    if isinstance(shards, (str, Path)):
        return str(shards)
    return [str(item) for item in shards]


def _make_decoder(
    input_transform: Optional[StandardizeFrame],
    wavelength_um: float,
    triplet: bool = False,
):
    transform = TupleTransform(
        input_transform=input_transform,
        target_transform=PhaseRadToMicrons(wavelength_um),
    )
    decoder_fn = decode_triplet if triplet else decode_pair
    return partial(decoder_fn, transform=transform)


def _build_webloader(
    dataset: wds.DataPipeline,
    num_workers: int,
    pin_memory: Optional[bool],
) -> wds.WebLoader:
    workers = int(num_workers)
    if workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {workers}.")

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    kwargs: dict = {
        "batch_size": None,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": use_pin_memory,
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = 2
    return wds.WebLoader(dataset, **kwargs)


def _build_eval_dataset(
    shards: ShardInput,
    decoder,
    batch_size: int,
    distributed: bool,
    partial_batches: bool,
) -> wds.DataPipeline:
    dataset_kwargs: dict = {
        "urls": _normalize_shards(shards),
        "resampled": False,
        "shardshuffle": False,
    }
    if distributed:
        dataset_kwargs["nodesplitter"] = wds.split_by_node
        dataset_kwargs["workersplitter"] = wds.split_by_worker

    return (
        wds.WebDataset(**dataset_kwargs)
        .map(decoder)
        .batched(int(batch_size), partial=partial_batches)
    )


def build_epoch_train_loader(
    shards: ShardInput,
    stats: DatasetStats,
    batch_size: int,
    steps_per_epoch: int,
    num_workers: int = 4,
    shuffle: int = 10000,
    shardshuffle: int | bool = 64,
    distributed: bool = False,
    pin_memory: Optional[bool] = None,
) -> wds.WebLoader:
    """Build a resampled training loader bounded to ``steps_per_epoch`` batches."""
    decoder = _make_decoder(
        input_transform=StandardizeFrame(stats.mean, stats.std),
        wavelength_um=stats.wavelength_um,
        triplet=False,
    )
    dataset_kwargs: dict = {
        "urls": _normalize_shards(shards),
        "resampled": True,
        "shardshuffle": False,
        "nodesplitter": wds.split_by_node,
        "workersplitter": wds.split_by_worker,
    }
    dataset = wds.WebDataset(**dataset_kwargs)
    if shuffle > 0:
        dataset = dataset.shuffle(int(shuffle))
    if int(steps_per_epoch) <= 0:
        raise ValueError(f"steps_per_epoch must be > 0, got {steps_per_epoch}.")
    dataset = dataset.map(decoder).batched(int(batch_size), partial=False)
    loader = _build_webloader(dataset, num_workers=num_workers, pin_memory=pin_memory)
    return loader.with_epoch(int(steps_per_epoch))


def build_train_loader(
    shards: ShardInput,
    stats: DatasetStats,
    batch_size: int,
    num_workers: int = 4,
    shuffle: int = 10000,
    shardshuffle: int | bool = 64,
    distributed: bool = False,
    pin_memory: Optional[bool] = None,
) -> wds.WebLoader:
    """Build an infinite resampled training stream (used for LR-range / Sobol sweeps)."""
    decoder = _make_decoder(
        input_transform=StandardizeFrame(stats.mean, stats.std),
        wavelength_um=stats.wavelength_um,
        triplet=False,
    )
    dataset_kwargs: dict = {
        "urls": _normalize_shards(shards),
        "resampled": True,
        "shardshuffle": False,
    }
    if distributed:
        dataset_kwargs["nodesplitter"] = wds.split_by_node
        dataset_kwargs["workersplitter"] = wds.split_by_worker

    dataset = wds.WebDataset(**dataset_kwargs)
    if shuffle > 0:
        dataset = dataset.shuffle(int(shuffle))
    dataset = dataset.map(decoder).batched(int(batch_size), partial=False)
    return _build_webloader(dataset, num_workers=num_workers, pin_memory=pin_memory)


def build_val_loader(
    shards: Optional[ShardInput],
    stats: DatasetStats,
    batch_size: int = 4,
    num_workers: int = 2,
    distributed: bool = False,
    partial: bool = True,
    pin_memory: Optional[bool] = None,
) -> Optional[wds.WebLoader]:
    """Build a non-resampled standardized validation loader."""
    if shards is None:
        return None
    decoder = _make_decoder(
        input_transform=StandardizeFrame(stats.mean, stats.std),
        wavelength_um=stats.wavelength_um,
        triplet=False,
    )
    dataset = _build_eval_dataset(
        shards=shards,
        decoder=decoder,
        batch_size=batch_size,
        distributed=distributed,
        partial_batches=partial,
    )
    return _build_webloader(dataset, num_workers=num_workers, pin_memory=pin_memory)


def build_test_loader(
    shards: Optional[ShardInput],
    stats: DatasetStats,
    batch_size: int = 32,
    num_workers: int = 2,
    distributed: bool = False,
    triplet: bool = False,
    partial: bool = True,
    pin_memory: Optional[bool] = None,
) -> Optional[wds.WebLoader]:
    """Build a standardized evaluation loader supporting pair or triplet schemas."""
    if shards is None:
        return None
    decoder = _make_decoder(
        input_transform=StandardizeFrame(stats.mean, stats.std),
        wavelength_um=stats.wavelength_um,
        triplet=triplet,
    )
    dataset = _build_eval_dataset(
        shards=shards,
        decoder=decoder,
        batch_size=batch_size,
        distributed=distributed,
        partial_batches=partial,
    )
    return _build_webloader(dataset, num_workers=num_workers, pin_memory=pin_memory)


def build_linear_calib_loader(
    shards: Optional[ShardInput],
    batch_size: int = 32,
    wavelength_um: float = WAVELENGTH_UM,
    num_workers: int = 2,
    distributed: bool = False,
    triplet: bool = False,
    partial: bool = True,
    pin_memory: Optional[bool] = None,
) -> Optional[wds.WebLoader]:
    """Build an unstandardized calibration loader for linear MAP reconstructors."""
    if shards is None:
        return None
    decoder = _make_decoder(
        input_transform=None,
        wavelength_um=wavelength_um,
        triplet=triplet,
    )
    dataset = _build_eval_dataset(
        shards=shards,
        decoder=decoder,
        batch_size=batch_size,
        distributed=distributed,
        partial_batches=partial,
    )
    return _build_webloader(dataset, num_workers=num_workers, pin_memory=pin_memory)


def build_linear_test_loader(
    shards: Optional[ShardInput],
    batch_size: int = 32,
    wavelength_um: float = WAVELENGTH_UM,
    num_workers: int = 2,
    distributed: bool = False,
    triplet: bool = False,
    partial: bool = True,
    pin_memory: Optional[bool] = None,
) -> Optional[wds.WebLoader]:
    """Build an unstandardized evaluation loader for linear MAP reconstructors."""
    if shards is None:
        return None
    decoder = _make_decoder(
        input_transform=None,
        wavelength_um=wavelength_um,
        triplet=triplet,
    )
    dataset = _build_eval_dataset(
        shards=shards,
        decoder=decoder,
        batch_size=batch_size,
        distributed=distributed,
        partial_batches=partial,
    )
    return _build_webloader(dataset, num_workers=num_workers, pin_memory=pin_memory)
