# src/ultimate_project/data/loaders.py
import webdataset as wds
from ultimate_project.data.decoding import decode_sample, decode_sample_nosignal
from torchvision.transforms import Normalize
from functools import partial
from ultimate_project.transforms import TupleTransform, PhaseRadToMicrons
from ultimate_project.constants import INPUT_MEAN, INPUT_STD, WAVELENGTH_UM

sample_transform = TupleTransform(input_transform=Normalize(mean=[INPUT_MEAN], std=[INPUT_STD]), 
                                      target_transform=PhaseRadToMicrons(WAVELENGTH_UM))
decode_with_tf = partial(decode_sample, transform=sample_transform)

decode_with_tf_nosignal = partial(decode_sample_nosignal, transform=sample_transform)

output_transform = sample_transform = TupleTransform(input_transform=None, 
                                      target_transform=PhaseRadToMicrons(WAVELENGTH_UM))
decode_with_tf_onlyout = partial(decode_sample, transform=output_transform)

def build_loader(args):
    dataset = (
        wds.WebDataset(
            args.shards,
            resampled=True,
            shardshuffle=args.shardshuffle,
            nodesplitter=wds.split_by_node,
            workersplitter=wds.split_by_worker,
        )
        .shuffle(args.shuffle)
        .map(decode_with_tf)
        .with_epoch(args.steps_per_epoch * args.batch_size)
        .batched(args.batch_size, partial=False)
    )

    loader_kwargs = dict(
        batch_size=None,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    loader = wds.WebLoader(dataset, **loader_kwargs)
    return loader

def build_train_loader(args):
    dataset = (
        wds.WebDataset(
            args.shards,
            resampled=True,
            shardshuffle=args.shardshuffle,
        )
        .shuffle(args.shuffle)
        .map(decode_with_tf)
        .batched(args.batch_size, partial=False)
    )

    kwargs = dict(
        batch_size=None,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    if args.num_workers > 0:
        kwargs["prefetch_factor"] = 2

    return wds.WebLoader(dataset, **kwargs)

def build_val_loader(args, distributed=False):
    if args.val_shards is None:
        return None

    dataset_kwargs = dict(
        urls=args.val_shards,
        resampled=False,
        shardshuffle=False,
    )

    if distributed:
        dataset_kwargs["nodesplitter"] = wds.split_by_node
        dataset_kwargs["workersplitter"] = wds.split_by_worker

    dataset = (
        wds.WebDataset(**dataset_kwargs)
        .map(decode_with_tf)
        .batched(args.val_batch_size, partial=False)
    )

    kwargs = dict(
        batch_size=None,
        shuffle=False,
        num_workers=max(1, min(args.num_workers, 2)),
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    if kwargs["num_workers"] > 0:
        kwargs["prefetch_factor"] = 2

    return wds.WebLoader(dataset, **kwargs)

def build_test_loader(args, distributed=False):
    if args.test_shards is None:
        return None

    dataset_kwargs = dict(
        urls=args.test_shards,
        resampled=False,
        shardshuffle=False,
    )

    if distributed:
        dataset_kwargs["nodesplitter"] = wds.split_by_node
        dataset_kwargs["workersplitter"] = wds.split_by_worker

    dataset = (
        wds.WebDataset(**dataset_kwargs)
        .map(decode_with_tf)
        .batched(args.batch_size, partial=False)
    )

    kwargs = dict(
        batch_size=None,
        shuffle=False,
        num_workers=max(1, min(args.num_workers, 2)),
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    if kwargs["num_workers"] > 0:
        kwargs["prefetch_factor"] = 2

    return wds.WebLoader(dataset, **kwargs)

def build_linear_test_loader(args, distributed=False):
    if args.test_shards is None:
        return None
    dataset_kwargs = dict(
        urls=args.test_shards,
        resampled=False,
        shardshuffle=False,
    )

    if distributed:
        dataset_kwargs["nodesplitter"] = wds.split_by_node
        dataset_kwargs["workersplitter"] = wds.split_by_worker

    dataset = (
        wds.WebDataset(**dataset_kwargs)
        .map(decode_with_tf_onlyout)
        .batched(args.batch_size, partial=False)
    )

    kwargs = dict(
        batch_size=None,
        shuffle=False,
        num_workers=max(1, min(args.num_workers, 2)),
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    if kwargs["num_workers"] > 0:
        kwargs["prefetch_factor"] = 2

    return wds.WebLoader(dataset, **kwargs)

def build_linear_calib_loader(args, distributed=False):
    if args.calib_shards is None:
        return None
    dataset_kwargs = dict(
        urls=args.calib_shards,
        resampled=False,
        shardshuffle=False,
    )

    if distributed:
        dataset_kwargs["nodesplitter"] = wds.split_by_node
        dataset_kwargs["workersplitter"] = wds.split_by_worker

    dataset = (
        wds.WebDataset(**dataset_kwargs)
        .map(decode_with_tf_onlyout)
        .batched(args.calib_batch_size, partial=False)
    )

    kwargs = dict(
        batch_size=None,
        shuffle=False,
        num_workers=max(1, min(args.num_workers, 2)),
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    if kwargs["num_workers"] > 0:
        kwargs["prefetch_factor"] = 2

    return wds.WebLoader(dataset, **kwargs)