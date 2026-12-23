"""SPECULA closed-loop exposure manifest, sharded .tar byte-offset indexing, and telemetry readers."""

from __future__ import annotations

import ast
from collections import Counter
import concurrent.futures
from contextlib import AbstractContextManager, nullcontext
import csv
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import io
import json
import math
import multiprocessing
import numbers
import os
from pathlib import Path
import struct
import sys
import tarfile
from typing import Any, BinaryIO, Literal, Mapping, Sequence

import numpy as np
import torch

COMPRESSED_TAR_SUFFIXES: tuple[str, ...] = (
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz2",
    ".tar.xz",
    ".txz",
    ".tar.zst",
    ".gz",
    ".bz2",
    ".xz",
    ".zst",
)
INDEX_FILENAME: str = "obs_stats_and_offsets.npz"


@dataclass(frozen=True)
class TarArraySlice:
    """Exact byte-offset descriptor for an uncompressed C-contiguous ``.npy`` array inside a ``.tar``."""

    offset: int
    size: int
    dtype_str: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ExposureSampleRef:
    """Unified immutable sample descriptor for loose exposure directories and ``.tar`` shard windows."""

    kind: Literal["dir", "tar"]
    exposure_dir: Path | None = None
    tar_path: Path | None = None
    sample_key: str = ""
    run_id: str | None = field(default=None, compare=False, hash=False)
    campaign: str | None = field(default=None, compare=False, hash=False)
    window_index: int | None = field(default=None, compare=False, hash=False)
    max_wind_mps: float | None = field(default=None, compare=False, hash=False)
    index_file: Path | None = field(default=None, compare=False, hash=False)
    index_sample_idx: int | None = field(default=None, compare=False, hash=False)
    arrays: dict[str, TarArraySlice] | None = field(default=None, compare=False, hash=False, repr=False)
    blobs: dict[str, tuple[int, int]] | None = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind == "dir":
            if self.exposure_dir is None:
                raise ValueError("ExposureSampleRef(kind='dir') requires exposure_dir")
            object.__setattr__(self, "exposure_dir", Path(self.exposure_dir).resolve())
        elif self.kind == "tar":
            if self.tar_path is None:
                raise ValueError("ExposureSampleRef(kind='tar') requires tar_path")
            object.__setattr__(self, "tar_path", Path(self.tar_path).resolve())
        else:
            raise ValueError(f"Unsupported ExposureSampleRef kind {self.kind!r}")

    @property
    def canonical_id(self) -> str:
        if self.kind == "dir":
            assert self.exposure_dir is not None
            return str(self.exposure_dir)
        assert self.tar_path is not None
        return f"{self.tar_path}#{self.sample_key}" if self.sample_key else str(self.tar_path)

    @property
    def name(self) -> str:
        if self.kind == "dir":
            assert self.exposure_dir is not None
            return self.exposure_dir.name
        assert self.tar_path is not None
        return self.sample_key if self.sample_key else self.tar_path.stem

    @property
    def safe_name(self) -> str:
        return self.name.replace("/", "_").replace("#", "_")

    def resolve(self) -> ExposureSampleRef:
        return self

    def __str__(self) -> str:
        return self.canonical_id


ExposureLike = ExposureSampleRef | Path | str


def _reject_compressed_tar_path_and_magic(tar_path: Path) -> int:
    lower_name = tar_path.name.lower()
    if any(lower_name.endswith(sfx) for sfx in COMPRESSED_TAR_SUFFIXES):
        raise ValueError(
            f"Compressed tar archive {tar_path} is not supported for zero-untar memmap slicing; "
            "supply uncompressed POSIX .tar shards"
        )
    if not tar_path.is_file():
        raise ValueError(f"Tar shard {tar_path} does not exist or is not a file")
    file_size = tar_path.stat().st_size
    with tar_path.open("rb") as fh:
        magic = fh.read(6)
    if (
        magic.startswith(b"\x1f\x8b")
        or magic.startswith(b"BZh")
        or magic.startswith(b"\xfd7zXZ\x00")
        or magic.startswith(b"\x28\xb5\x2f\xfd")
    ):
        raise ValueError(
            f"Compressed tar archive {tar_path} detected via magic bytes; "
            "supply uncompressed POSIX .tar shards"
        )
    return file_size


def _split_tar_member_name(raw_name: str) -> tuple[str, str] | None:
    name = raw_name.strip()
    while name.startswith("./"):
        name = name[2:]
    name = name.lstrip("/")
    if not name or name.endswith("/"):
        return None
    slash_idx = name.rfind("/")
    base = name[slash_idx + 1 :]
    if not base or base.startswith(".") or "." not in base:
        return None
    dot_count = base.count(".")
    if dot_count >= 2:
        key_tail, field_stem, ext = base.rsplit(".", 2)
        if not key_tail or not field_stem or not ext:
            return None
        sample_key = f"{name[: slash_idx + 1]}{key_tail}" if slash_idx >= 0 else key_tail
        return sample_key, f"{field_stem}.{ext}"
    if slash_idx >= 0:
        return name[:slash_idx], base
    return "", base


def _parse_npy_header_at(
    fh: BinaryIO,
    member_offset: int,
    member_size: int,
    where: str,
) -> TarArraySlice:
    if member_offset < 0 or member_size < 10:
        raise ValueError(f"Invalid or truncated .npy member ({member_size} bytes) in {where}")
    fh.seek(member_offset)
    prefix = fh.read(min(member_size, 12))
    if len(prefix) < 10 or prefix[:6] != b"\x93NUMPY":
        raise ValueError(f"Missing \\x93NUMPY magic header in {where}")
    major, minor = prefix[6], prefix[7]
    if major == 1:
        hdr_len = int(struct.unpack("<H", prefix[8:10])[0])
        hdr_start = 10
    elif major in (2, 3):
        if len(prefix) < 12:
            raise ValueError(f"Truncated .npy v{major}.{minor} header prefix in {where}")
        hdr_len = int(struct.unpack("<I", prefix[8:12])[0])
        hdr_start = 12
    else:
        raise ValueError(f"Unsupported .npy format version {major}.{minor} in {where}")

    data_rel_offset = hdr_start + hdr_len
    if data_rel_offset > member_size:
        raise ValueError(f"Truncated .npy header (header_end={data_rel_offset} > size={member_size}) in {where}")

    fh.seek(member_offset + hdr_start)
    hdr_bytes = fh.read(hdr_len)
    try:
        hdr_text = hdr_bytes.decode("utf-8") if major >= 3 else hdr_bytes.decode("latin1")
        header = ast.literal_eval(hdr_text.strip())
    except Exception as exc:
        raise ValueError(f"Malformed .npy header dictionary in {where}: {exc}") from exc

    if not isinstance(header, dict) or not {"descr", "fortran_order", "shape"}.issubset(header):
        raise ValueError(f"Incomplete .npy header dictionary in {where}")
    if bool(header["fortran_order"]):
        raise ValueError(
            f"Fortran-ordered .npy array (fortran_order=True) in {where} is not supported for C-contiguous memmap"
        )

    try:
        dtype = np.dtype(header["descr"])
    except Exception as exc:
        raise ValueError(f"Unsupported .npy dtype descr={header['descr']!r} in {where}") from exc
    if dtype.hasobject:
        raise ValueError(f"Object/pickled .npy dtype {dtype!r} is rejected in {where}")
    if dtype.itemsize > 1 and dtype.byteorder == ">":
        raise ValueError(
            f"Big-endian .npy dtype {dtype.str!r} is not supported in {where}; expected little-endian"
        )

    raw_shape = header["shape"]
    if not isinstance(raw_shape, tuple) or any(isinstance(d, bool) or int(d) < 0 for d in raw_shape):
        raise ValueError(f"Invalid .npy shape={raw_shape!r} in {where}")
    shape = tuple(int(d) for d in raw_shape)
    num_elems = math.prod(shape) if shape else 1
    payload_bytes = int(num_elems) * int(dtype.itemsize)
    if data_rel_offset + payload_bytes != member_size:
        raise ValueError(
            f".npy payload size mismatch in {where}: header+payload={data_rel_offset + payload_bytes} "
            f"!= tar member size {member_size}"
        )
    return TarArraySlice(
        offset=int(member_offset + data_rel_offset),
        size=payload_bytes,
        dtype_str=dtype.str,
        shape=shape,
    )


@lru_cache(maxsize=64)
def _scan_tar_shard_cached(
    tar_path_str: str,
    mtime_ns: int,
    file_size: int,
) -> tuple[tuple[str, ...], dict[str, dict[str, TarArraySlice]], dict[str, dict[str, tuple[int, int]]]]:
    del mtime_ns
    tar_path = Path(tar_path_str)
    sample_order: list[str] = []
    seen_keys: set[str] = set()
    arrays_by_sample: dict[str, dict[str, TarArraySlice]] = {}
    blobs_by_sample: dict[str, dict[str, tuple[int, int]]] = {}

    try:
        tf_ctx = tarfile.open(tar_path, mode="r:")
    except tarfile.TarError as exc:
        raise ValueError(f"Invalid or compressed tar shard {tar_path}: {exc}") from exc

    with tf_ctx as tf, tar_path.open("rb") as raw_fh:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parsed = _split_tar_member_name(member.name)
            if parsed is None:
                continue
            s_key, field_name = parsed
            off = int(member.offset_data)
            sz = int(member.size)
            if off < 0 or sz < 0 or off + sz > file_size:
                raise ValueError(
                    f"Tar member {member.name!r} in {tar_path} exceeds archive bounds ({off}+{sz} > {file_size})"
                )
            if s_key not in seen_keys:
                seen_keys.add(s_key)
                sample_order.append(s_key)
                arrays_by_sample[s_key] = {}
                blobs_by_sample[s_key] = {}

            where = f"{tar_path}#{member.name}"
            if field_name.endswith(".npy"):
                arrays_by_sample[s_key][field_name] = _parse_npy_header_at(raw_fh, off, sz, where)
            else:
                blobs_by_sample[s_key][field_name] = (off, sz)

    if not sample_order:
        raise ValueError(f"Tar shard {tar_path} contains no exposure sample members")
    return tuple(sample_order), arrays_by_sample, blobs_by_sample


def scan_tar_shard(
    tar_path: Path | str,
) -> tuple[tuple[str, ...], dict[str, dict[str, TarArraySlice]], dict[str, dict[str, tuple[int, int]]]]:
    """Parse uncompressed ``.tar`` + ``.npy`` headers without untarring or reading array bodies."""
    resolved = Path(tar_path).resolve()
    file_size = _reject_compressed_tar_path_and_magic(resolved)
    st = resolved.stat()
    return _scan_tar_shard_cached(str(resolved), int(st.st_mtime_ns), int(file_size))


def _ensure_tar_ref_hydrated(ref: ExposureSampleRef) -> tuple[dict[str, TarArraySlice], dict[str, tuple[int, int]]]:
    assert ref.kind == "tar" and ref.tar_path is not None
    if ref.arrays is not None and ref.blobs is not None:
        return ref.arrays, ref.blobs
    keys, arr_map, blob_map = scan_tar_shard(ref.tar_path)
    target_key = ref.sample_key
    if not target_key and len(keys) == 1:
        target_key = keys[0]
    if target_key not in arr_map:
        raise ValueError(f"Sample key {ref.sample_key!r} not found in {ref.tar_path} (available: {list(keys[:5])})")
    return arr_map[target_key], blob_map[target_key]


def _read_exact_into(
    fh: BinaryIO,
    mv: memoryview,
    offset: int,
    size: int,
    where: object,
) -> None:
    if offset < 0 or size < 0:
        raise ValueError(f"Invalid read range offset={offset} size={size} in {where}")
    fh.seek(int(offset))
    bytes_read = 0
    readinto_fn = getattr(fh, "readinto", None)
    if readinto_fn is not None:
        while bytes_read < size:
            chunk = readinto_fn(mv[bytes_read:])
            if not chunk:
                break
            bytes_read += int(chunk)
    else:
        while bytes_read < size:
            data = fh.read(size - bytes_read)
            if not data:
                break
            n = len(data)
            mv[bytes_read : bytes_read + n] = data
            bytes_read += n
    if bytes_read != size:
        raise ValueError(
            f"Short read at offset={offset} size={size} (got {bytes_read} bytes) in {where}"
        )


def _read_tar_blob_bytes(
    tar_path: Path,
    offset: int,
    size: int,
    *,
    fh: BinaryIO | None = None,
) -> bytes:
    if size == 0:
        return b""
    if size < 0 or offset < 0:
        raise ValueError(f"Invalid read range offset={offset} size={size} in {tar_path}")
    buf = bytearray(int(size))
    mv = memoryview(buf)
    try:
        if fh is None:
            with tar_path.open("rb") as owned_fh:
                _read_exact_into(owned_fh, mv, int(offset), int(size), tar_path)
        else:
            _read_exact_into(fh, mv, int(offset), int(size), tar_path)
    finally:
        mv.release()
    return bytes(buf)


def _read_tar_npy(
    tar_path: Path,
    slice_info: TarArraySlice,
    *,
    indices: Any = None,
    out_dtype: Any = None,
    fh: BinaryIO | None = None,
) -> np.ndarray:
    """Read an uncompressed ``.npy`` slice from ``tar_path`` (sequential ``readinto`` when full, ``memmap`` when indexed)."""
    item_dtype = np.dtype(slice_info.dtype_str)
    target_dtype = item_dtype if out_dtype is None else np.dtype(out_dtype)
    if slice_info.size == 0 or 0 in slice_info.shape:
        empty = np.empty(slice_info.shape, dtype=target_dtype)
        return empty if indices is None else np.array(empty[indices], dtype=target_dtype, copy=True)

    # Full-array fast path: direct sequential read into a freshly allocated C-contiguous buffer,
    # bypassing transient mmap creation and 4 KB page-fault overhead for both aligned and unaligned offsets.
    if indices is None and not item_dtype.hasobject and item_dtype.byteorder in ("=", "<", "|"):
        buf = np.empty(slice_info.shape, dtype=item_dtype, order="C")
        if int(slice_info.size) != int(buf.nbytes):
            raise ValueError(
                f"TarArraySlice byte size mismatch in {tar_path}: slice_info.size={slice_info.size} "
                f"!= expected {buf.nbytes} for shape={slice_info.shape} dtype={item_dtype}"
            )
        mv = memoryview(buf).cast("B")
        try:
            if fh is None:
                with tar_path.open("rb") as owned_fh:
                    _read_exact_into(owned_fh, mv, int(slice_info.offset), int(slice_info.size), tar_path)
            else:
                _read_exact_into(fh, mv, int(slice_info.offset), int(slice_info.size), tar_path)
        finally:
            mv.release()
        if buf.dtype == target_dtype:
            return buf
        return buf.astype(target_dtype, order="C", copy=False)

    fh_ctx: AbstractContextManager[BinaryIO] = nullcontext(fh) if fh is not None else tar_path.open("rb")
    if slice_info.offset % item_dtype.itemsize == 0:
        with fh_ctx as active_fh:
            mm = np.memmap(
                active_fh,
                dtype=item_dtype,
                mode="r",
                offset=int(slice_info.offset),
                shape=slice_info.shape,
            )
            try:
                view = mm if indices is None else mm[indices]
                out = np.array(view, dtype=target_dtype, copy=True, order="C")
            finally:
                raw_mmap = getattr(mm, "_mmap", None)
                if raw_mmap is not None:
                    raw_mmap.close()
                del mm
        return out

    # Unaligned byte-offset safety path: map raw bytes as uint8, copy only requested slice, then view as item_dtype.
    with fh_ctx as active_fh:
        u8_shape = (*slice_info.shape, int(item_dtype.itemsize))
        mm_u8 = np.memmap(
            active_fh,
            dtype=np.uint8,
            mode="r",
            offset=int(slice_info.offset),
            shape=u8_shape,
        )
        try:
            u8_sel = np.array(
                mm_u8 if indices is None else mm_u8[indices],
                dtype=np.uint8,
                copy=True,
                order="C",
            )
        finally:
            raw_mmap = getattr(mm_u8, "_mmap", None)
            if raw_mmap is not None:
                raw_mmap.close()
            del mm_u8
    sliced_shape = u8_sel.shape[:-1]
    viewed = u8_sel.view(item_dtype).reshape(sliced_shape)
    return np.array(viewed, dtype=target_dtype, copy=True, order="C")


def _read_dir_npy(
    path: Path,
    *,
    indices: Any = None,
    out_dtype: Any = None,
) -> np.ndarray:
    arr_mmap = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        view = arr_mmap if indices is None else arr_mmap[indices]
        target_dtype = arr_mmap.dtype if out_dtype is None else np.dtype(out_dtype)
        out = np.array(view, dtype=target_dtype, copy=True, order="C")
    finally:
        raw_mmap = getattr(arr_mmap, "_mmap", None)
        if raw_mmap is not None:
            raw_mmap.close()
        del arr_mmap
    return out


@lru_cache(maxsize=16)
def _load_index_npz_cached(index_path_str: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns
    index_path = Path(index_path_str)
    with np.load(index_path, allow_pickle=False) as npz:
        raw = {k: np.array(npz[k], copy=True) for k in npz.files}

    index_dir = index_path.parent
    shard_paths = [
        (index_dir / str(rel)).resolve()
        for rel in raw["shard_paths"].tolist()
    ]
    field_names: list[str] = [str(x) for x in raw["field_names"].tolist()]
    dtype_strs: list[str] = [str(x) for x in raw["dtype_strs"].tolist()]

    sample_shard_idx = raw["sample_shard_idx"]
    sample_keys = raw["sample_keys"]
    sample_obs_idx = raw["sample_obs_idx"]
    sample_is_long_psf = raw["sample_is_long_psf"]
    sample_window_index = raw["sample_window_index"]
    sample_member_start = raw["sample_member_start"]

    member_field_idx = raw["member_field_idx"]
    member_offset = raw["member_offset"]
    member_size = raw["member_size"]
    member_dtype_idx = raw["member_dtype_idx"]
    member_ndim = raw["member_ndim"]
    member_shape = raw["member_shape"]

    run_ids: list[str] = [str(x) for x in raw["run_id"].tolist()]
    campaigns: list[str] = [str(x) for x in raw["campaign"].tolist()]
    max_winds = raw["max_wind_mps"]

    lookup_by_shard_and_key: dict[tuple[Path, str], int] = {}
    single_sample_by_shard: dict[Path, list[int]] = {}
    long_psf_by_run_id: dict[str, int] = {}
    long_psf_by_obs_idx: dict[int, int] = {}
    for s_idx in range(len(sample_keys)):
        s_path = shard_paths[int(sample_shard_idx[s_idx])]
        s_key = str(sample_keys[s_idx])
        lookup_by_shard_and_key[(s_path, s_key)] = s_idx
        single_sample_by_shard.setdefault(s_path, []).append(s_idx)
        if int(sample_is_long_psf[s_idx]) != 0:
            obs_i = int(sample_obs_idx[s_idx])
            long_psf_by_obs_idx.setdefault(obs_i, s_idx)
            long_psf_by_run_id.setdefault(run_ids[obs_i], s_idx)

    def build_ref(s_idx: int) -> ExposureSampleRef:
        s_path = shard_paths[int(sample_shard_idx[s_idx])]
        s_key = str(sample_keys[s_idx])
        obs_i = int(sample_obs_idx[s_idx])
        w_idx = int(sample_window_index[s_idx])
        m0 = int(sample_member_start[s_idx])
        m1 = int(sample_member_start[s_idx + 1])
        arrays: dict[str, TarArraySlice] = {}
        blobs: dict[str, tuple[int, int]] = {}
        for m_i in range(m0, m1):
            fname = field_names[int(member_field_idx[m_i])]
            off = int(member_offset[m_i])
            sz = int(member_size[m_i])
            ndim = int(member_ndim[m_i])
            if ndim >= 0:
                dt_str = dtype_strs[int(member_dtype_idx[m_i])]
                shp = tuple(int(member_shape[m_i, d]) for d in range(ndim))
                arrays[fname] = TarArraySlice(offset=off, size=sz, dtype_str=dt_str, shape=shp)
            else:
                blobs[fname] = (off, sz)
        return ExposureSampleRef(
            kind="tar",
            tar_path=s_path,
            sample_key=s_key,
            run_id=run_ids[obs_i],
            campaign=campaigns[obs_i],
            window_index=(w_idx if w_idx >= 0 else None),
            max_wind_mps=float(max_winds[obs_i]),
            index_file=index_path,
            index_sample_idx=s_idx,
            arrays=arrays,
            blobs=blobs,
        )

    return {
        "index_path": index_path,
        "raw": raw,
        "lookup": lookup_by_shard_and_key,
        "by_shard": single_sample_by_shard,
        "sample_is_long_psf": sample_is_long_psf,
        "long_psf_by_run_id": long_psf_by_run_id,
        "long_psf_by_obs_idx": long_psf_by_obs_idx,
        "build_ref": build_ref,
    }


def _load_index_npz(index_path: Path) -> dict[str, Any]:
    resolved = index_path.resolve()
    if not resolved.is_file():
        raise ValueError(f"SPECULA index file {resolved} does not exist")
    return _load_index_npz_cached(str(resolved), int(resolved.stat().st_mtime_ns))


def _discover_nearby_index_file(tar_path: Path) -> Path | None:
    for parent in (tar_path.parent, *tar_path.parents):
        cand = parent / INDEX_FILENAME
        if cand.is_file():
            return cand.resolve()
        cand_sub = parent / "manifests" / INDEX_FILENAME
        if cand_sub.is_file():
            return cand_sub.resolve()
    return None


def _resolve_dataset_shards(
    dataset_dir: Path,
    ds_json: Mapping[str, Any] | None,
) -> list[tuple[Path, int | None, int | None]]:
    """Resolve ``dataset.json['shards']`` accepting both CfCA dict entries and plain string filenames."""
    shard_entries = ds_json.get("shards") if isinstance(ds_json, Mapping) else None
    if isinstance(shard_entries, list) and shard_entries:
        resolved: list[tuple[Path, int | None, int | None]] = []
        for entry in shard_entries:
            if isinstance(entry, Mapping):
                raw_file = entry.get("file")
                if not isinstance(raw_file, str) or not raw_file.strip():
                    raise ValueError(
                        f"Expected non-empty 'file' string in shard entry {entry!r} under {dataset_dir}"
                    )
                exp_samples: int | None = None
                if "samples" in entry and entry["samples"] is not None:
                    if isinstance(entry["samples"], bool) or int(entry["samples"]) < 0:
                        raise ValueError(f"Invalid shard 'samples' in {entry!r} under {dataset_dir}")
                    exp_samples = int(entry["samples"])
                exp_bytes: int | None = None
                if "bytes" in entry and entry["bytes"] is not None:
                    if isinstance(entry["bytes"], bool) or int(entry["bytes"]) < 0:
                        raise ValueError(f"Invalid shard 'bytes' in {entry!r} under {dataset_dir}")
                    exp_bytes = int(entry["bytes"])
                tar_p = (dataset_dir / raw_file.strip()).resolve()
                resolved.append((tar_p, exp_samples, exp_bytes))
            elif isinstance(entry, str) and entry.strip():
                resolved.append(((dataset_dir / entry.strip()).resolve(), None, None))
            else:
                raise ValueError(f"Unsupported shard specification {entry!r} in {dataset_dir / 'dataset.json'}")
        return resolved
    return [(p.resolve(), None, None) for p in sorted(dataset_dir.glob("data-*.tar"))]


def coerce_exposure_ref(
    entry: ExposureLike | tuple[ExposureLike, float],
    *,
    base_dir: Path | None = None,
    index_file: Path | None = None,
) -> ExposureSampleRef:
    """Normalize a directory path, ``<tar>#<key>``, single-sample ``.tar``/dir, or ``ExposureSampleRef``."""
    if isinstance(entry, tuple):
        entry = entry[0]
    if isinstance(entry, ExposureSampleRef):
        return entry

    raw_text = str(entry).strip()
    if not raw_text:
        raise ValueError("Empty exposure reference")

    anchor = base_dir if base_dir is not None else Path.cwd()
    if "#" in raw_text:
        raw_tar_part, sample_key = raw_text.split("#", 1)
        tar_path = Path(raw_tar_part)
        if not tar_path.is_absolute():
            tar_path = (anchor / tar_path).resolve()
        else:
            tar_path = tar_path.resolve()
        idx_cand = index_file.resolve() if index_file is not None else _discover_nearby_index_file(tar_path)
        if idx_cand is not None and idx_cand.is_file():
            idx_data = _load_index_npz(idx_cand)
            s_idx = idx_data["lookup"].get((tar_path, sample_key))
            if s_idx is not None:
                return idx_data["build_ref"](s_idx)
        keys, arr_map, blob_map = scan_tar_shard(tar_path)
        if sample_key not in arr_map:
            raise ValueError(f"Sample key {sample_key!r} not found in {tar_path} (available: {list(keys[:5])})")
        return ExposureSampleRef(
            kind="tar",
            tar_path=tar_path,
            sample_key=sample_key,
            arrays=arr_map[sample_key],
            blobs=blob_map[sample_key],
        )

    cand_path = Path(raw_text)
    if not cand_path.is_absolute():
        cand_path = (anchor / cand_path).resolve()
    else:
        cand_path = cand_path.resolve()

    lower_name = cand_path.name.lower()
    if lower_name.endswith(".tar") or any(lower_name.endswith(sfx) for sfx in COMPRESSED_TAR_SUFFIXES):
        _reject_compressed_tar_path_and_magic(cand_path)
        idx_cand = index_file.resolve() if index_file is not None else _discover_nearby_index_file(cand_path)
        if idx_cand is not None and idx_cand.is_file():
            idx_data = _load_index_npz(idx_cand)
            s_list = idx_data["by_shard"].get(cand_path, [])
            if len(s_list) == 1:
                return idx_data["build_ref"](s_list[0])
        keys, arr_map, blob_map = scan_tar_shard(cand_path)
        if len(keys) != 1:
            raise ValueError(
                f"Tar shard {cand_path} contains {len(keys)} samples; specify '<tar_path>#<sample_key>'"
            )
        only_key = keys[0]
        return ExposureSampleRef(
            kind="tar",
            tar_path=cand_path,
            sample_key=only_key,
            arrays=arr_map[only_key],
            blobs=blob_map[only_key],
        )

    # Check if cand_path is a SPECULA shard directory (e.g. obs_XXXXXX/dataset/long_exposures) holding a 1-sample .tar.
    if cand_path.is_dir():
        has_loose_files = any(
            (cand_path / fn).is_file()
            for fn in ("shwfs_frames.npy", "residual_phase.npy", "psf_j.npy", "meta.json", "pupil.npy")
        )
        if not has_loose_files:
            ds_meta_path = cand_path / "dataset.json"
            if ds_meta_path.is_file():
                ds_meta_obj = json.loads(ds_meta_path.read_text(encoding="utf-8"))
                if isinstance(ds_meta_obj, Mapping):
                    ds_shards = _resolve_dataset_shards(cand_path, ds_meta_obj)
                    if len(ds_shards) == 1:
                        return coerce_exposure_ref(ds_shards[0][0], index_file=index_file)
            tar_candidates = sorted(cand_path.glob("*.tar"))
            if len(tar_candidates) == 1:
                return coerce_exposure_ref(tar_candidates[0], index_file=index_file)

    return ExposureSampleRef(kind="dir", exposure_dir=cand_path)


def _has_member(ref: ExposureSampleRef, field_name: str) -> bool:
    if ref.kind == "dir":
        assert ref.exposure_dir is not None
        return (ref.exposure_dir / field_name).is_file()
    arrs, blobs = _ensure_tar_ref_hydrated(ref)
    return field_name in arrs or field_name in blobs


def _member_shape_and_dtype(ref: ExposureSampleRef, field_name: str) -> tuple[tuple[int, ...], np.dtype[Any]]:
    if ref.kind == "dir":
        assert ref.exposure_dir is not None
        fpath = ref.exposure_dir / field_name
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing {field_name} in {ref}")
        arr = np.load(fpath, mmap_mode="r", allow_pickle=False)
        try:
            return tuple(int(s) for s in arr.shape), arr.dtype
        finally:
            raw_mmap = getattr(arr, "_mmap", None)
            if raw_mmap is not None:
                raw_mmap.close()
            del arr
    arrs, _blobs = _ensure_tar_ref_hydrated(ref)
    if field_name not in arrs:
        raise FileNotFoundError(f"Missing {field_name} in {ref}")
    sl = arrs[field_name]
    return sl.shape, np.dtype(sl.dtype_str)


def _read_member_npy(
    ref: ExposureSampleRef,
    field_name: str,
    *,
    indices: Any = None,
    out_dtype: Any = None,
    fh: BinaryIO | None = None,
) -> np.ndarray:
    if ref.kind == "dir":
        assert ref.exposure_dir is not None
        fpath = ref.exposure_dir / field_name
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing {field_name} in {ref}")
        return _read_dir_npy(fpath, indices=indices, out_dtype=out_dtype)
    assert ref.tar_path is not None
    arrs, _blobs = _ensure_tar_ref_hydrated(ref)
    if field_name not in arrs:
        raise FileNotFoundError(f"Missing {field_name} in {ref}")
    return _read_tar_npy(ref.tar_path, arrs[field_name], indices=indices, out_dtype=out_dtype, fh=fh)


def _read_meta_with_fh(
    ref: ExposureSampleRef,
    *,
    fh: BinaryIO | None = None,
) -> dict[str, object]:
    if ref.kind == "dir":
        assert ref.exposure_dir is not None
        meta_path = ref.exposure_dir / "meta.json"
        if not meta_path.is_file():
            return {}
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {meta_path}")
        return data

    assert ref.tar_path is not None
    _arrs, blobs = _ensure_tar_ref_hydrated(ref)
    if "meta.json" not in blobs:
        return {}
    off, sz = blobs["meta.json"]
    raw = _read_tar_blob_bytes(ref.tar_path, off, sz, fh=fh)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {ref}#meta.json")
    return data


def exposure_meta(target: ExposureLike | tuple[ExposureLike, float]) -> dict[str, object]:
    """Load ``meta.json`` from a directory or ``.tar`` window, returning ``{}`` when absent."""
    return _read_meta_with_fh(coerce_exposure_ref(target))


def _validate_pupil_array(pupil: np.ndarray | torch.Tensor) -> np.ndarray:
    arr = pupil.detach().cpu().numpy() if torch.is_tensor(pupil) else np.asarray(pupil)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all() or (arr < 0).any() or not (arr > 0).any():
        raise ValueError("Supply a finite nonnegative 2D pupil array with illuminated pixels")
    return arr


def _read_pupil_with_fh(
    ref: ExposureSampleRef,
    *,
    fh: BinaryIO | None = None,
) -> np.ndarray:
    if ref.index_file is not None and ref.index_file.is_file():
        idx_data = _load_index_npz(ref.index_file)
        if "pupil" in idx_data["raw"] and _has_member(ref, "pupil.npy"):
            return _validate_pupil_array(idx_data["raw"]["pupil"])
    raw_pupil = _read_member_npy(ref, "pupil.npy", out_dtype=np.float32, fh=fh)
    return _validate_pupil_array(raw_pupil)


def exposure_pupil(target: ExposureLike | tuple[ExposureLike, float]) -> np.ndarray:
    """Load and validate ``pupil.npy`` as a contiguous ``float32`` 2D array."""
    return _read_pupil_with_fh(coerce_exposure_ref(target))


def exposure_field_catalog(
    target: ExposureLike | tuple[ExposureLike, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate ``(field_ids, field_xy_arcsec)`` from a directory or ``.tar`` sample."""
    ref = coerce_exposure_ref(target)
    field_ids = _read_member_npy(ref, "field_ids.npy")
    field_xy = _read_member_npy(ref, "field_xy_arcsec.npy")
    _validate_field_catalog(field_ids, field_xy, exp_dir=str(ref))
    return field_ids, field_xy


def exposure_psf_stamps(
    target: ExposureLike | tuple[ExposureLike, float],
    *,
    indices: Any = None,
    dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(psf_j, psf_k)`` arrays via transient ``O(1)``-FD ``memmap``."""
    ref = coerce_exposure_ref(target)
    psf_j = _read_member_npy(ref, "psf_j.npy", indices=indices, out_dtype=dtype)
    psf_k = _read_member_npy(ref, "psf_k.npy", indices=indices, out_dtype=dtype)
    return psf_j, psf_k


def exposure_residual_phase(
    target: ExposureLike | tuple[ExposureLike, float],
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Load ``residual_phase.npy`` via transient ``O(1)``-FD ``memmap``."""
    ref = coerce_exposure_ref(target)
    return _read_member_npy(ref, "residual_phase.npy", out_dtype=dtype)


def exposure_controller_commands(
    target: ExposureLike | tuple[ExposureLike, float],
    *,
    dtype: Any = np.float32,
) -> np.ndarray | None:
    """Load ``controller_commands.npy`` when present, returning ``None`` otherwise."""
    ref = coerce_exposure_ref(target)
    if not _has_member(ref, "controller_commands.npy"):
        return None
    return _read_member_npy(ref, "controller_commands.npy", out_dtype=dtype)


def exposure_window_sort_key(
    target: ExposureLike | tuple[ExposureLike, float],
    order_fallback: int,
) -> tuple[int, int, int]:
    """Sort key ordering multi-window exposures by ``window_index``, ``start_tick``, or ``time_ticks[0]``."""
    ref = coerce_exposure_ref(target)
    if ref.window_index is not None:
        return (0, int(ref.window_index), order_fallback)
    meta = exposure_meta(ref)
    if "window_index" in meta and meta["window_index"] is not None:
        return (0, int(meta["window_index"]), order_fallback)  # type: ignore[arg-type]
    if "start_tick" in meta and meta["start_tick"] is not None:
        return (1, int(meta["start_tick"]), order_fallback)  # type: ignore[arg-type]
    if _has_member(ref, "time_ticks.npy"):
        ticks = _read_member_npy(ref, "time_ticks.npy", indices=slice(0, 1)).reshape(-1)
        if len(ticks) > 0:
            return (2, int(ticks[0]), order_fallback)
    return (3, order_fallback, order_fallback)


def _row_uses_extended_ref(row: Mapping[str, str | None], fieldnames: Sequence[str]) -> bool:
    extra_cols = {"tar_path", "sample_key", "index_file", "campaign", "run_id", "window_index"}
    if any(col in fieldnames and (row.get(col) or "").strip() for col in extra_cols):
        return True
    raw_dir = (row.get("exposure_dir") or "").strip()
    lower = raw_dir.lower()
    return "#" in raw_dir or lower.endswith(".tar") or any(lower.endswith(sfx) for sfx in COMPRESSED_TAR_SUFFIXES)


def _build_manifest_row_ref(
    row: Mapping[str, str | None],
    manifest_dir: Path,
) -> ExposureSampleRef:
    raw_index = (row.get("index_file") or "").strip()
    index_path = (manifest_dir / raw_index).resolve() if raw_index else None

    raw_tar = (row.get("tar_path") or "").strip()
    raw_key = (row.get("sample_key") or "").strip()
    raw_exp = (row.get("exposure_dir") or "").strip()

    if raw_tar:
        spec = f"{raw_tar}#{raw_key}" if raw_key else raw_tar
        ref = coerce_exposure_ref(spec, base_dir=manifest_dir, index_file=index_path)
    else:
        if not raw_exp:
            raise ValueError("Manifest contains an empty exposure_dir entry")
        ref = coerce_exposure_ref(raw_exp, base_dir=manifest_dir, index_file=index_path)

    raw_run_id = (row.get("run_id") or "").strip() or ref.run_id
    raw_campaign = (row.get("campaign") or "").strip() or ref.campaign
    raw_win_idx = (row.get("window_index") or "").strip()
    win_idx = int(raw_win_idx) if raw_win_idx else ref.window_index
    raw_wind = (row.get("max_wind_mps") or "").strip()
    wind_val = float(raw_wind) if raw_wind else ref.max_wind_mps

    return ExposureSampleRef(
        kind=ref.kind,
        exposure_dir=ref.exposure_dir,
        tar_path=ref.tar_path,
        sample_key=ref.sample_key,
        run_id=raw_run_id,
        campaign=raw_campaign,
        window_index=win_idx,
        max_wind_mps=wind_val,
        index_file=ref.index_file,
        index_sample_idx=ref.index_sample_idx,
        arrays=ref.arrays,
        blobs=ref.blobs,
    )


def _assert_not_long_psf(ref: ExposureSampleRef, context: str) -> None:
    if ref.index_file is not None and ref.index_sample_idx is not None and ref.index_file.is_file():
        idx_data = _load_index_npz(ref.index_file)
        if int(idx_data["sample_is_long_psf"][ref.index_sample_idx]) != 0:
            raise ValueError(
                f"Exposure {ref} has sample_kind='long_psf', which is excluded from {context}"
            )
        return
    meta = exposure_meta(ref)
    if meta.get("sample_kind") == "long_psf":
        raise ValueError(
            f"Exposure {ref} has meta.json sample_kind='long_psf', which is excluded from {context}"
        )


def read_exposures(
    path: Path | str,
    default_wind: float | None = None,
) -> list[tuple[Path | ExposureSampleRef, float]]:
    """Read exposure references and maximum wind speeds (m/s) from a CSV manifest, rejecting ``long_psf``."""
    manifest_path = Path(path)
    records: list[tuple[Path | ExposureSampleRef, float]] = []
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        if "exposure_dir" not in fieldnames and "tar_path" not in fieldnames:
            raise ValueError("The manifest needs an exposure_dir column")
        for row in reader:
            raw_exp = (row.get("exposure_dir") or "").strip()
            raw_tar = (row.get("tar_path") or "").strip()
            if not raw_exp and not raw_tar:
                raise ValueError(f"Manifest {manifest_path} contains an empty exposure_dir entry")

            use_ext = _row_uses_extended_ref(row, fieldnames)
            ref = _build_manifest_row_ref(row, manifest_path.parent)
            _assert_not_long_psf(ref, "MultiMAE pretraining")

            raw_wind = (row.get("max_wind_mps") or "").strip()
            wind_cand: Any = raw_wind if raw_wind != "" else (
                ref.max_wind_mps if ref.max_wind_mps is not None else default_wind
            )
            if wind_cand is None or isinstance(wind_cand, bool) or not math.isfinite(float(wind_cand)) or float(wind_cand) < 0:
                raise ValueError(f"Supply a finite nonnegative maximum wind speed for {ref}")
            wind_f = float(wind_cand)

            if use_ext or ref.kind == "tar":
                records.append((ref, wind_f))
            else:
                assert ref.exposure_dir is not None
                records.append((ref.exposure_dir, wind_f))

    if not records:
        raise ValueError("Empty exposure manifest")
    return records


def read_supervised_exposures(
    path: Path | str,
    *,
    reject_long_psf: bool = True,
) -> list[Path | ExposureSampleRef]:
    """Read supervised exposure directories or ``.tar`` windows from a CSV manifest."""
    manifest_path = Path(path)
    records: list[Path | ExposureSampleRef] = []
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        if "exposure_dir" not in fieldnames and "tar_path" not in fieldnames:
            raise ValueError("The manifest needs an exposure_dir column")
        for row in reader:
            raw_exp = (row.get("exposure_dir") or "").strip()
            raw_tar = (row.get("tar_path") or "").strip()
            if not raw_exp and not raw_tar:
                raise ValueError(f"Manifest {manifest_path} contains an empty exposure_dir entry")

            use_ext = _row_uses_extended_ref(row, fieldnames)
            ref = _build_manifest_row_ref(row, manifest_path.parent)
            if reject_long_psf:
                _assert_not_long_psf(ref, "supervised training and model evaluation")

            if use_ext or ref.kind == "tar":
                records.append(ref)
            else:
                assert ref.exposure_dir is not None
                records.append(ref.exposure_dir)

    if not records:
        raise ValueError("Empty exposure manifest")
    return records


def exposure_frames(
    directory: ExposureLike,
    pupil: np.ndarray,
    cadence_s: float,
) -> torch.Tensor:
    """Load ``[1, T, H, W]`` float32 SHWFS electron frames and validate pupil and frame cadence."""
    ref = coerce_exposure_ref(directory)
    expected_pupil = _validate_pupil_array(pupil)
    if not _has_member(ref, "pupil.npy"):
        raise ValueError(f"Missing pupil.npy in {ref}")
    loaded_pupil = exposure_pupil(ref)
    if loaded_pupil.shape != expected_pupil.shape or not np.allclose(loaded_pupil, expected_pupil, rtol=0.0, atol=1e-7):
        raise ValueError(f"The registered pupil differs in {ref}")

    frames = _read_member_npy(ref, "shwfs_frames.npy", out_dtype=np.float32)
    if frames.ndim != 3 or not len(frames):
        raise ValueError(f"Expected [T,H,W] detector electrons in {ref}")

    if _has_member(ref, "time_ticks.npy"):
        ticks = _read_member_npy(ref, "time_ticks.npy").reshape(-1)
        if len(ticks) != len(frames) or (
            len(frames) > 1 and not np.allclose(np.diff(ticks), cadence_s * 1e9, rtol=0, atol=0.5)
        ):
            raise ValueError(f"Frame times disagree with the configured cadence in {ref}")
    return torch.from_numpy(frames)[None]


def validate_command_timestamps(
    directory: ExposureLike,
    frames: int,
    cadence_s: float,
    delay_steps: int = 1,
) -> None:
    """Verify ``dm_command_time_ticks.npy`` precedes ``time_ticks.npy`` by ``delay_steps * cadence_s``."""
    ref = coerce_exposure_ref(directory)
    if delay_steps < 0:
        raise ValueError("command_delay_steps must be nonnegative")
    meta = exposure_meta(ref)
    if "applied_command_delay_steps" in meta and int(meta["applied_command_delay_steps"]) != delay_steps:  # type: ignore[arg-type]
        raise ValueError(
            f"meta.json applied_command_delay_steps={meta['applied_command_delay_steps']} "
            f"disagrees with configured command_delay_steps={delay_steps} in {ref}"
        )
    if not _has_member(ref, "dm_command_time_ticks.npy"):
        return
    cmd_ticks = _read_member_npy(ref, "dm_command_time_ticks.npy").reshape(-1)
    if len(cmd_ticks) != frames or not np.isfinite(cmd_ticks).all():
        raise ValueError(f"Expected {frames} finite dm_command_time_ticks in {ref}")
    step_ns = cadence_s * 1e9
    if frames > 1 and not np.allclose(np.diff(cmd_ticks), step_ns, rtol=0, atol=0.5):
        raise ValueError(f"DM command times disagree with the configured cadence in {ref}")
    if not _has_member(ref, "time_ticks.npy"):
        raise ValueError(
            f"dm_command_time_ticks.npy requires time_ticks.npy to verify command delay in {ref}"
        )
    ticks = _read_member_npy(ref, "time_ticks.npy").reshape(-1)
    if len(ticks) != frames or not np.isfinite(ticks).all():
        raise ValueError(f"Expected {frames} finite time_ticks in {ref}")
    expected_lag = delay_steps * step_ns
    if not np.allclose(ticks - cmd_ticks, expected_lag, rtol=0, atol=0.5):
        raise ValueError(
            f"dm_command_time_ticks disagrees with expected {delay_steps}-step ({expected_lag:.0f} ns) "
            f"delay relative to time_ticks in {ref}"
        )


def _load_auxiliary_npz(
    ref: ExposureSampleRef,
    name: str,
    *,
    fh: BinaryIO | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    fname = f"{name}.npz"
    if ref.kind == "dir":
        assert ref.exposure_dir is not None
        path = ref.exposure_dir / fname
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            return np.array(data["values"], copy=True), np.array(data["frame_positions"], copy=True)

    assert ref.tar_path is not None
    _arrs, blobs = _ensure_tar_ref_hydrated(ref)
    if fname not in blobs:
        return None
    off, sz = blobs[fname]
    raw = _read_tar_blob_bytes(ref.tar_path, off, sz, fh=fh)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return np.array(data["values"], copy=True), np.array(data["frame_positions"], copy=True)


def exposure_readings(
    directory: ExposureLike,
    names: Sequence[str],
    modes: int,
    frames: int,
    *,
    cadence_s: float = 0.002,
    delay_steps: int = 1,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Load applied DM commands and optional auxiliary telemetry readings for an exposure."""
    ref = coerce_exposure_ref(directory)
    validate_command_timestamps(ref, frames, cadence_s, delay_steps=delay_steps)
    commands = _read_member_npy(ref, "dm_commands.npy")
    if commands.shape != (frames, modes):
        raise ValueError(f"Expected one applied {modes}-mode command per detector frame in {ref}")
    readings: dict[str, tuple[np.ndarray, np.ndarray | None]] = {"dm": (commands, None)}
    for name in names:
        aux = _load_auxiliary_npz(ref, name)
        if aux is not None:
            values, times = aux
            if values.ndim != 2 or min(values.shape) < 1 or times.shape != (len(values),):
                raise ValueError(f"Expected values [readings, features] and frame_positions [readings] for {name} in {ref}")
            if not np.isfinite(times).all():
                raise ValueError(f"Nonfinite acquisition times for {name} in {ref}")
            readings[name] = (values, times)
    for name, (values, _) in readings.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name} measurements in {ref}")
    return readings


def _try_fast_indexed_dm_scales(
    refs: list[ExposureSampleRef],
    names: Sequence[str],
    modes: int,
    cadence_s: float,
    delay_steps: int,
) -> dict[str, np.ndarray] | None:
    if names or not refs:
        return None
    if any(r.index_file is None or r.index_sample_idx is None for r in refs):
        return None

    total_dm_sq = np.zeros(modes, dtype=np.float64)
    total_frames = 0
    by_index: dict[Path, list[int]] = {}
    for r in refs:
        assert r.index_file is not None and r.index_sample_idx is not None
        by_index.setdefault(r.index_file.resolve(), []).append(int(r.index_sample_idx))

    for idx_path, sample_indices in by_index.items():
        if not idx_path.is_file():
            return None
        idx_data = _load_index_npz(idx_path)
        raw = idx_data["raw"]
        idx_cadence = float(np.asarray(raw["indexed_cadence_s"]).reshape(-1)[0])
        idx_delay = int(np.asarray(raw["indexed_command_delay_steps"]).reshape(-1)[0])
        if not math.isclose(idx_cadence, cadence_s, rel_tol=0.0, abs_tol=1e-12) or idx_delay != delay_steps:
            return None
        win_dm_sq = raw["window_dm_sum_sq"]
        win_dm_cnt = raw["window_dm_frame_count"]
        if win_dm_sq.ndim != 2 or win_dm_sq.shape[1] != modes:
            return None
        sel = np.asarray(sample_indices, dtype=np.int64)
        if (win_dm_cnt[sel] <= 0).any():
            return None
        total_dm_sq += np.sum(win_dm_sq[sel], axis=0, dtype=np.float64)
        total_frames += int(np.sum(win_dm_cnt[sel], dtype=np.int64))

    if total_frames <= 0:
        return None
    rms = np.sqrt(total_dm_sq / float(total_frames))
    return {"dm": np.where(rms > 0.0, rms, 1.0).astype(np.float32)}


def training_scales(
    records: Sequence[tuple[ExposureLike, float] | ExposureLike],
    names: Sequence[str],
    modes: int,
    *,
    cadence_s: float = 0.002,
    delay_steps: int = 1,
) -> dict[str, np.ndarray]:
    """Compute per-feature float32 RMS normalization scales across training exposure records."""
    if delay_steps < 0:
        raise ValueError("command_delay_steps must be nonnegative")
    refs = [coerce_exposure_ref(entry) for entry in records]
    fast = _try_fast_indexed_dm_scales(refs, names, modes, cadence_s, delay_steps)
    if fast is not None:
        return fast

    squares: dict[str, np.ndarray] = {}
    samples: Counter[str] = Counter()
    for ref in refs:
        frames_shape, _ = _member_shape_and_dtype(ref, "shwfs_frames.npy")
        if len(frames_shape) != 3 or frames_shape[0] < 1:
            raise ValueError(f"Expected [T,H,W] shwfs_frames.npy in {ref}")
        n_frames = int(frames_shape[0])
        for name, (values, _) in exposure_readings(
            ref, names, modes, n_frames, cadence_s=cadence_s, delay_steps=delay_steps
        ).items():
            if name in squares and squares[name].size != values.shape[1]:
                raise ValueError(f"Inconsistent feature count for {name} in {ref}")
            total = np.einsum("ij,ij->j", values, values, dtype=np.float64)
            squares[name] = squares[name] + total if name in squares else total
            samples[name] += len(values)
    missing = set(names).difference(samples)
    if missing:
        raise ValueError(f"No training readings for {sorted(missing)}")
    scales: dict[str, np.ndarray] = {}
    for name, total in squares.items():
        rms = np.sqrt(total / samples[name])
        scales[name] = np.where(rms > 0, rms, 1.0).astype(np.float32)
    return scales


def batch_tensor(array: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Convert an unbatched numpy array into a [1, ...] float32 tensor on ``device``."""
    return torch.from_numpy(np.array(array, copy=True, dtype=np.float32)).unsqueeze(0).to(device)


def _resolve_run_id_from_ref_and_meta(
    ref: ExposureSampleRef,
    meta: Mapping[str, object] | None = None,
) -> str | None:
    if ref.run_id is not None:
        if isinstance(ref.run_id, bool) or not str(ref.run_id).strip():
            raise ValueError(f"Invalid run_id={ref.run_id!r} in {ref}")
        return str(ref.run_id).strip()
    meta_map = exposure_meta(ref) if meta is None else meta
    if "run_id" not in meta_map or meta_map["run_id"] is None:
        return None
    raw = meta_map["run_id"]
    if isinstance(raw, bool) or not str(raw).strip():
        raise ValueError(f"Invalid meta.json run_id={raw!r} in {ref}")
    return str(raw).strip()


def exposure_run_id(directory: ExposureLike | tuple[ExposureLike, float]) -> str | None:
    """Return the normalized ``run_id`` string for an exposure directory or ``.tar`` window, or ``None``."""
    return _resolve_run_id_from_ref_and_meta(coerce_exposure_ref(directory))


def resolve_long_psf_exposure_ref(
    window_ref: ExposureLike | tuple[ExposureLike, float],
) -> ExposureSampleRef | None:
    """Resolve the matching ``dataset/long_exposures`` (``sample_kind == 'long_psf'``) reference in ``O(1)``.

    Uses ``obs_stats_and_offsets.npz`` (``sample_is_long_psf == True``) directly with zero filesystem
    or ``.tar`` scans when indexed, falling back to sibling ``<dataset_dir>/long_exposures`` (``.tar``
    or loose directory) for un-indexed fixtures and returning ``None`` without warnings when absent.
    """
    ref = coerce_exposure_ref(window_ref)
    idx_cand: Path | None = None
    if ref.index_file is not None and ref.index_file.is_file():
        idx_cand = ref.index_file.resolve()
    elif ref.kind == "tar" and ref.tar_path is not None:
        idx_cand = _discover_nearby_index_file(ref.tar_path)
    elif ref.kind == "dir" and ref.exposure_dir is not None:
        idx_cand = _discover_nearby_index_file(ref.exposure_dir)

    if idx_cand is not None and idx_cand.is_file():
        idx_data = _load_index_npz(idx_cand)
        if (
            ref.index_sample_idx is not None
            and ref.index_file is not None
            and ref.index_file.resolve() == idx_cand
        ):
            obs_i = int(idx_data["raw"]["sample_obs_idx"][ref.index_sample_idx])
            long_s_idx = idx_data["long_psf_by_obs_idx"].get(obs_i)
            if long_s_idx is not None:
                return idx_data["build_ref"](long_s_idx)
        else:
            rid = _resolve_run_id_from_ref_and_meta(ref)
            if rid is not None:
                long_s_idx = idx_data["long_psf_by_run_id"].get(rid)
                if long_s_idx is not None:
                    return idx_data["build_ref"](long_s_idx)

    anchor_parent: Path | None = None
    if ref.kind == "tar" and ref.tar_path is not None:
        anchor_parent = ref.tar_path.parent
    elif ref.kind == "dir" and ref.exposure_dir is not None:
        anchor_parent = ref.exposure_dir.parent

    if anchor_parent is not None:
        cand_dirs: list[Path] = [anchor_parent / "long_exposures"]
        if anchor_parent.name in ("short_exposures", "windows", "exposures", "short_psf"):
            cand_dirs.append(anchor_parent.parent / "long_exposures")
        for long_dir in cand_dirs:
            if not long_dir.is_dir():
                continue
            has_content = (
                any(
                    (long_dir / fn).is_file()
                    for fn in ("psf_j.npy", "psf_k.npy", "meta.json", "field_ids.npy")
                )
                or (long_dir / "dataset.json").is_file()
                or any(long_dir.glob("*.tar"))
            )
            if has_content:
                return coerce_exposure_ref(long_dir, index_file=idx_cand)

    return None


def _resolve_campaign_from_ref_and_meta(
    ref: ExposureSampleRef,
    meta: Mapping[str, object] | None = None,
) -> str | None:
    if ref.campaign is not None and str(ref.campaign).strip():
        return str(ref.campaign).strip()
    meta_map = exposure_meta(ref) if meta is None else meta
    raw_meta_camp = meta_map.get("campaign")
    if raw_meta_camp is not None and not isinstance(raw_meta_camp, bool) and str(raw_meta_camp).strip():
        return str(raw_meta_camp).strip()

    anchor = ref.exposure_dir if ref.kind == "dir" else ref.tar_path
    if anchor is not None:
        for parent in (anchor, *list(anchor.parents)[:4]):
            obs_json = parent / "observation.json"
            if obs_json.is_file():
                try:
                    obs_data = json.loads(obs_json.read_text(encoding="utf-8"))
                except Exception:
                    obs_data = {}
                if isinstance(obs_data, Mapping):
                    c_val = obs_data.get("campaign")
                    if c_val is not None and not isinstance(c_val, bool) and str(c_val).strip():
                        return str(c_val).strip()
                break
    return None


def exposure_campaign(directory: ExposureLike | tuple[ExposureLike, float]) -> str | None:
    """Return the SPECULA campaign identifier (e.g. ``reference_profile``, ``intermediate_profile``), or ``None``."""
    return _resolve_campaign_from_ref_and_meta(coerce_exposure_ref(directory))


def validate_disjoint_exposure_splits(
    train_records: Sequence[tuple[ExposureLike, float] | ExposureLike],
    val_records: Sequence[tuple[ExposureLike, float] | ExposureLike],
) -> None:
    """Verify training and validation splits share neither exposure references nor ``run_id``."""
    train_refs = [coerce_exposure_ref(item) for item in train_records]
    val_refs = [coerce_exposure_ref(item) for item in val_records]

    train_ids = {r.canonical_id for r in train_refs}
    val_ids = {r.canonical_id for r in val_refs}
    shared_dirs = sorted(train_ids.intersection(val_ids))
    if shared_dirs:
        raise ValueError(
            f"Training and validation manifests share exposure directory path(s): {shared_dirs}"
        )

    train_run_ids = {rid for r in train_refs if (rid := exposure_run_id(r)) is not None}
    val_run_ids = {rid for r in val_refs if (rid := exposure_run_id(r)) is not None}
    shared_run_ids = sorted(train_run_ids.intersection(val_run_ids))
    if shared_run_ids:
        raise ValueError(
            f"Training and validation manifests share SPECULA meta.json run_id(s): {shared_run_ids}"
        )


def _resolve_bands_nm_from_ref_and_meta(
    ref: ExposureSampleRef,
    meta: Mapping[str, object] | None = None,
    *,
    fh: BinaryIO | None = None,
) -> tuple[float, float]:
    raw_pair: tuple[object, object] | None = None
    if _has_member(ref, "bands_nm.npy"):
        arr = _read_member_npy(ref, "bands_nm.npy", fh=fh).reshape(-1)
        if arr.size != 2:
            raise ValueError(f"Expected 2 wavelengths in bands_nm.npy for {ref}, got shape {arr.shape}")
        raw_pair = (float(arr[0]), float(arr[1]))
    else:
        meta_map = _read_meta_with_fh(ref, fh=fh) if meta is None else meta
        raw_bands = meta_map.get("bands_nm")
        if isinstance(raw_bands, Mapping):
            lowered = {str(k).lower(): v for k, v in raw_bands.items()}
            if "j" not in lowered or "k" not in lowered:
                raise ValueError(f"Expected J and K keys in meta.json bands_nm for {ref}")
            raw_pair = (lowered["j"], lowered["k"])
        elif isinstance(raw_bands, (list, tuple)):
            if len(raw_bands) != 2:
                raise ValueError(f"Expected 2 wavelengths in meta.json bands_nm for {ref}")
            raw_pair = (raw_bands[0], raw_bands[1])
        elif raw_bands is not None:
            raise ValueError(f"Unsupported meta.json bands_nm={raw_bands!r} in {ref}")

    if raw_pair is None:
        return (1250.0, 2200.0)
    j_raw, k_raw = raw_pair
    if isinstance(j_raw, bool) or isinstance(k_raw, bool):
        raise ValueError(f"Invalid boolean wavelength in {ref}")
    j_nm = float(j_raw)  # type: ignore[arg-type]
    k_nm = float(k_raw)  # type: ignore[arg-type]
    if not (math.isfinite(j_nm) and math.isfinite(k_nm) and j_nm > 0.0 and k_nm > 0.0):
        raise ValueError(f"Wavelengths must be finite and positive in {ref}")
    return (j_nm, k_nm)


def _analytical_pixel_scale_mas(
    wavelength_nm: float,
    *,
    pupil_diameter_px: int,
    fft_size: int,
    diameter_m: float,
) -> float:
    if not (math.isfinite(wavelength_nm) and wavelength_nm > 0.0):
        raise ValueError("wavelength_nm must be finite and positive")
    if not (math.isfinite(diameter_m) and diameter_m > 0.0):
        raise ValueError("diameter_m must be finite and positive")
    if pupil_diameter_px < 1 or fft_size < 1:
        raise ValueError("pupil_diameter_px and fft_size must be positive")
    rad_per_px = (float(pupil_diameter_px) / float(fft_size)) * (wavelength_nm * 1e-9 / float(diameter_m))
    return float(rad_per_px * (180.0 * 3600.0 * 1000.0 / math.pi))


def _resolve_pixel_scales_mas_from_meta(
    ref: ExposureSampleRef,
    meta: Mapping[str, object],
    bands_nm: tuple[float, float],
    *,
    pupil_diameter_px: int,
    fft_size: int,
    diameter_m: float,
) -> tuple[float, float]:
    if meta:
        raw = meta.get("pixel_scale_mas")
        if raw is not None:
            if isinstance(raw, Mapping):
                lowered = {str(k).lower(): v for k, v in raw.items()}
                if "j" in lowered and "k" in lowered:
                    pair = (lowered["j"], lowered["k"])
                elif "psf_j" in lowered and "psf_k" in lowered:
                    pair = (lowered["psf_j"], lowered["psf_k"])
                else:
                    raise ValueError(f"Expected J and K keys in meta.json pixel_scale_mas in {ref}")
            elif isinstance(raw, (list, tuple)) and len(raw) == 2:
                pair = (raw[0], raw[1])
            else:
                raise ValueError(f"Unsupported meta.json pixel_scale_mas={raw!r} in {ref}")
            if any(isinstance(v, bool) or not math.isfinite(float(v)) or float(v) <= 0.0 for v in pair):  # type: ignore[arg-type]
                raise ValueError(f"Nonpositive or invalid pixel_scale_mas={raw!r} in {ref}")
            return (float(pair[0]), float(pair[1]))  # type: ignore[arg-type]

    return (
        _analytical_pixel_scale_mas(
            bands_nm[0],
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
            diameter_m=diameter_m,
        ),
        _analytical_pixel_scale_mas(
            bands_nm[1],
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
            diameter_m=diameter_m,
        ),
    )


def exposure_bands_nm(directory: ExposureLike | tuple[ExposureLike, float]) -> tuple[float, float]:
    """Return ``(j_wavelength_nm, k_wavelength_nm)`` for an exposure (default ``(1250.0, 2200.0)``)."""
    return _resolve_bands_nm_from_ref_and_meta(coerce_exposure_ref(directory))


def _validate_phase_metadata(meta: Mapping[str, object], where: object) -> None:
    if "phase_wavelength_nm" in meta and meta["phase_wavelength_nm"] is not None:
        wl = meta["phase_wavelength_nm"]
        if isinstance(wl, bool) or not math.isclose(float(wl), 1250.0, rel_tol=0.0, abs_tol=1e-3):  # type: ignore[arg-type]
            raise ValueError(
                f"Expected residual_phase at 1250 nm in {where}, got {wl!r}"
            )
    if "phase_unit" in meta and meta["phase_unit"] is not None and meta["phase_unit"] != "rad":
        raise ValueError(f"Expected residual_phase in 'rad' in {where}, got {meta['phase_unit']!r}")


def _try_fast_indexed_phase_rms(
    refs: list[ExposureSampleRef],
    pupil_arr: np.ndarray,
) -> float | None:
    if not refs or any(r.index_file is None or r.index_sample_idx is None for r in refs):
        return None

    total_sq = 0.0
    total_count = 0
    by_index: dict[Path, list[int]] = {}
    for r in refs:
        assert r.index_file is not None and r.index_sample_idx is not None
        by_index.setdefault(r.index_file.resolve(), []).append(int(r.index_sample_idx))

    for idx_path, sample_indices in by_index.items():
        if not idx_path.is_file():
            return None
        idx_data = _load_index_npz(idx_path)
        raw = idx_data["raw"]
        idx_pupil = np.asarray(raw["pupil"], dtype=np.float32)
        if idx_pupil.shape != pupil_arr.shape or not np.allclose(idx_pupil, pupil_arr, rtol=0.0, atol=1e-7):
            return None
        win_sq = raw["window_phase_sum_sq"]
        win_cnt = raw["window_phase_pixel_count"]
        sel = np.asarray(sample_indices, dtype=np.int64)
        if (win_cnt[sel] <= 0).any():
            return None
        total_sq += float(np.sum(win_sq[sel], dtype=np.float64))
        total_count += int(np.sum(win_cnt[sel], dtype=np.int64))

    if total_count <= 0:
        return None
    rms = math.sqrt(total_sq / float(total_count))
    return float(rms) if rms > 0.0 else 1.0


def training_phase_rms(
    records: Sequence[tuple[ExposureLike, float] | ExposureLike],
    pupil: np.ndarray | torch.Tensor,
) -> float:
    """Compute piston-removed illuminated residual phase RMS (1250 nm rad) in float64 across training exposures."""
    if not records:
        raise ValueError("Cannot estimate training_phase_rms from empty exposure records")
    pupil_arr = _validate_pupil_array(pupil)
    refs = [coerce_exposure_ref(entry) for entry in records]
    fast = _try_fast_indexed_phase_rms(refs, pupil_arr)
    if fast is not None:
        return fast

    illuminated = pupil_arr > 0
    total_sq = 0.0
    total_count = 0

    for ref in refs:
        if _has_member(ref, "pupil.npy"):
            loaded_p = exposure_pupil(ref)
            if loaded_p.shape != pupil_arr.shape or not np.allclose(loaded_p, pupil_arr, rtol=0.0, atol=1e-7):
                raise ValueError(f"The registered pupil differs in {ref}")
        meta = exposure_meta(ref)
        _validate_phase_metadata(meta, ref)

        phase = _read_member_npy(ref, "residual_phase.npy")
        if phase.ndim != 3 or len(phase) < 1 or phase.shape[1:] != pupil_arr.shape:
            raise ValueError(
                f"Expected [T, {pupil_arr.shape[0]}, {pupil_arr.shape[1]}] residual_phase in {ref}"
            )
        if "n_frames" in meta and meta["n_frames"] is not None and int(meta["n_frames"]) != len(phase):  # type: ignore[arg-type]
            raise ValueError(
                f"meta.json n_frames={meta['n_frames']} disagrees with residual_phase length {len(phase)} in {ref}"
            )
        illum = np.asarray(phase[:, illuminated], dtype=np.float64)
        if not np.isfinite(illum).all():
            raise ValueError(f"Nonfinite residual_phase over illuminated pupil in {ref}")
        demeaned = illum - illum.mean(axis=-1, keepdims=True)
        total_sq += float(np.sum(demeaned * demeaned, dtype=np.float64))
        total_count += int(demeaned.size)

    rms = math.sqrt(total_sq / total_count)
    return float(rms) if rms > 0.0 else 1.0


def _validate_field_catalog(
    field_ids: np.ndarray,
    field_xy_arcsec: np.ndarray | None = None,
    exp_dir: Path | str | None = None,
) -> int:
    where_msg = f" in {exp_dir}" if exp_dir is not None else ""
    if field_ids.ndim != 1 or len(field_ids) < 1:
        raise ValueError(f"Expected 1D nonempty field_ids{where_msg}")
    if len(np.unique(field_ids)) != len(field_ids):
        raise ValueError(f"field_ids must be distinct{where_msg}")
    on_axis_rows = np.flatnonzero(field_ids == -1)
    if len(on_axis_rows) != 1:
        raise ValueError(f"Expected exactly one on-axis field_id == -1{where_msg}")
    on_axis_idx = int(on_axis_rows[0])
    if field_xy_arcsec is not None:
        if field_xy_arcsec.shape != (len(field_ids), 2) or not np.isfinite(field_xy_arcsec).all():
            raise ValueError(f"Expected finite [N, 2] field_xy_arcsec matching field_ids{where_msg}")
        if not np.allclose(field_xy_arcsec[on_axis_idx], 0.0, rtol=0.0, atol=1e-6):
            raise ValueError(
                f"On-axis field (field_id == -1) must lie within 1e-6 arcsec of (0, 0){where_msg}, "
                f"got {field_xy_arcsec[on_axis_idx].tolist()}"
            )
    return on_axis_idx


def sample_training_field_indices(
    field_ids: np.ndarray,
    num_fields: int = 16,
    *,
    generator: torch.Generator | None = None,
) -> np.ndarray:
    """Select the on-axis field (``field_ids == -1``) plus ``num_fields - 1`` uniform distinct off-axis fields."""
    if isinstance(num_fields, bool) or int(num_fields) < 1:
        raise ValueError("num_fields must be a positive integer")
    on_axis_idx = _validate_field_catalog(np.asarray(field_ids))
    k = min(int(num_fields), len(field_ids))
    if k == 1:
        return np.array([on_axis_idx], dtype=np.int64)
    off_axis = np.flatnonzero(np.asarray(field_ids) != -1).astype(np.int64)
    gen_device = generator.device if generator is not None else torch.device("cpu")
    perm = torch.randperm(len(off_axis), generator=generator, device=gen_device)[: k - 1].cpu().numpy()
    return np.concatenate(([on_axis_idx], off_axis[perm])).astype(np.int64)


def select_stratified_field_indices(
    field_ids: np.ndarray,
    field_xy_arcsec: np.ndarray,
    num_fields: int | str = 64,
) -> np.ndarray:
    """Deterministically select ``on_axis`` plus radially stratified off-axis fields up to ``'all'``."""
    ids_arr = np.asarray(field_ids)
    xy_arr = np.asarray(field_xy_arcsec, dtype=np.float64)
    on_axis_idx = _validate_field_catalog(ids_arr, xy_arr)

    if isinstance(num_fields, str):
        token = num_fields.strip().lower()
        if token == "all":
            k = len(ids_arr)
        else:
            try:
                k = int(token)
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported query panel specification {num_fields!r}; expected positive int or 'all'"
                ) from exc
            if k < 1:
                raise ValueError("num_fields must be positive")
    elif isinstance(num_fields, int) and not isinstance(num_fields, bool) and num_fields >= 1:
        k = int(num_fields)
    else:
        raise ValueError(
            f"Unsupported query panel specification {num_fields!r}; expected positive int or 'all'"
        )

    off_axis = np.flatnonzero(ids_arr != -1).astype(np.int64)
    if k >= len(ids_arr):
        return np.concatenate(([on_axis_idx], off_axis)).astype(np.int64)
    if k == 1:
        return np.array([on_axis_idx], dtype=np.int64)

    m = k - 1
    xy_off = xy_arr[off_axis]
    radii = np.hypot(xy_off[:, 0], xy_off[:, 1])
    angles = np.arctan2(xy_off[:, 1], xy_off[:, 0])
    order = np.lexsort((off_axis, angles, np.round(radii, 9)))
    sorted_off = off_axis[order]
    n_off = len(sorted_off)
    if m == 1:
        chosen = sorted_off[[n_off // 2]]
    else:
        positions = np.floor(
            np.arange(m, dtype=np.float64) * float(n_off - 1) / float(m - 1) + 0.5
        ).astype(np.int64)
        chosen = sorted_off[positions]
    return np.concatenate(([on_axis_idx], chosen)).astype(np.int64)


def exposure_phase_and_psf_queries(
    directory: ExposureLike,
    pupil: np.ndarray | torch.Tensor,
    *,
    mode: Literal["train", "val"] = "train",
    num_fields: int | str | None = None,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    frames_expected: int | None = None,
    flux_atol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice residual phase and queried J/K PSF stamps, returning ``(phase_j_rad, queries, target_stamps)``."""
    from ultimate_project.training.psfr_losses import normalize_psf_stamps

    if mode not in ("train", "val"):
        raise ValueError(f"Unsupported query mode {mode!r}; expected 'train' or 'val'")
    ref = coerce_exposure_ref(directory)
    pupil_arr = _validate_pupil_array(pupil)
    if _has_member(ref, "pupil.npy"):
        loaded_p = exposure_pupil(ref)
        if loaded_p.shape != pupil_arr.shape or not np.allclose(loaded_p, pupil_arr, rtol=0.0, atol=1e-7):
            raise ValueError(f"The registered pupil differs in {ref}")

    meta = exposure_meta(ref)
    _validate_phase_metadata(meta, ref)

    phase_arr = _read_member_npy(ref, "residual_phase.npy", out_dtype=np.float32)
    if phase_arr.ndim != 3 or len(phase_arr) < 1 or phase_arr.shape[1:] != pupil_arr.shape:
        raise ValueError(
            f"Expected [T, {pupil_arr.shape[0]}, {pupil_arr.shape[1]}] residual_phase in {ref}"
        )
    n_frames = int(len(phase_arr))
    if frames_expected is not None and n_frames != int(frames_expected):
        raise ValueError(
            f"residual_phase has {n_frames} frames, expected {frames_expected} in {ref}"
        )
    if "n_frames" in meta and meta["n_frames"] is not None and int(meta["n_frames"]) != n_frames:  # type: ignore[arg-type]
        raise ValueError(
            f"meta.json n_frames={meta['n_frames']} disagrees with residual_phase length {n_frames} in {ref}"
        )
    if not np.isfinite(phase_arr[:, pupil_arr > 0]).all():
        raise ValueError(f"Nonfinite residual_phase over illuminated pupil in {ref}")

    field_ids, field_xy = exposure_field_catalog(ref)
    if mode == "train":
        panel_spec = 16 if num_fields is None else num_fields
        if isinstance(panel_spec, (str, bool)):
            raise ValueError("Training mode num_fields must be a positive integer")
        selected = sample_training_field_indices(field_ids, int(panel_spec), generator=generator)
    else:
        panel_spec_val: int | str = 64 if num_fields is None else num_fields
        selected = select_stratified_field_indices(field_ids, field_xy, panel_spec_val)

    j_shape, _ = _member_shape_and_dtype(ref, "psf_j.npy")
    k_shape, _ = _member_shape_and_dtype(ref, "psf_k.npy")
    if (
        len(j_shape) != 3
        or k_shape != j_shape
        or j_shape[0] != len(field_ids)
        or j_shape[1] != j_shape[2]
        or j_shape[1] < 1
    ):
        raise ValueError(f"Expected matching [N_fields, S, S] psf_j.npy and psf_k.npy in {ref}")

    stamp_side = int(j_shape[1])
    j_sel, k_sel = exposure_psf_stamps(ref, indices=selected, dtype=np.float32)
    summed = np.empty((2 * len(selected), stamp_side, stamp_side), dtype=np.float32)
    summed[0::2] = j_sel
    summed[1::2] = k_sel
    stamps = normalize_psf_stamps(
        torch.from_numpy(summed).unsqueeze(0),
        n_frames=n_frames,
        flux_atol=flux_atol,
    ).to(device)

    j_nm, k_nm = exposure_bands_nm(ref)
    xy_sel = np.asarray(field_xy[selected], dtype=np.float32)
    q_arr = np.empty((2 * len(selected), 3), dtype=np.float32)
    q_arr[0::2, :2] = xy_sel
    q_arr[1::2, :2] = xy_sel
    q_arr[0::2, 2] = float(j_nm)
    q_arr[1::2, 2] = float(k_nm)
    queries = torch.from_numpy(q_arr).unsqueeze(0).to(device)

    phase = torch.from_numpy(phase_arr).unsqueeze(0).to(device)
    return phase, queries, stamps


def _resolve_exposure_n_frames(ref: ExposureSampleRef, meta: Mapping[str, object]) -> int:
    candidates: list[int] = []
    if "n_frames" in meta and meta["n_frames"] is not None:
        raw_n = meta["n_frames"]
        if isinstance(raw_n, bool) or int(raw_n) < 1:  # type: ignore[arg-type]
            raise ValueError(f"Invalid meta.json n_frames={raw_n!r} in {ref}")
        candidates.append(int(raw_n))  # type: ignore[arg-type]
    for fname in ("shwfs_frames.npy", "residual_phase.npy"):
        if _has_member(ref, fname):
            shp, _ = _member_shape_and_dtype(ref, fname)
            if len(shp) != 3 or shp[0] < 1:
                raise ValueError(f"Expected 3D nonempty {fname} in {ref}")
            candidates.append(int(shp[0]))
    if not candidates:
        raise ValueError(
            f"Cannot determine n_frames for {ref}; supply meta.json['n_frames'], "
            "shwfs_frames.npy, or residual_phase.npy"
        )
    if len(set(candidates)) != 1:
        raise ValueError(f"Inconsistent frame counts {candidates} across files in {ref}")
    return candidates[0]


def _validate_flux_atol(flux_atol: float) -> float:
    if isinstance(flux_atol, bool) or not isinstance(flux_atol, numbers.Real):
        raise ValueError("flux_atol must be a finite nonnegative number")
    atol_f = float(flux_atol)
    if not math.isfinite(atol_f) or atol_f < 0.0:
        raise ValueError("flux_atol must be a finite nonnegative number")
    return atol_f


def _accumulate_exposure_psf_baseline(
    ref: ExposureSampleRef,
    accum: np.ndarray,
    *,
    n_frames: int | float,
    n_fields: int,
    side: int,
    chunk_size: int,
    flux_atol: float,
) -> None:
    """Stream one exposure's J/K stamps into ``accum`` (``[N_fields, 2, S, S]`` float64) with exposure-wide scale locking."""
    if isinstance(n_frames, bool) or not isinstance(n_frames, numbers.Real):
        raise ValueError("n_frames must be a finite positive number")
    n_frames_f = float(n_frames)
    if not math.isfinite(n_frames_f) or n_frames_f <= 0.0:
        raise ValueError("n_frames must be a finite positive number")

    atol_f = _validate_flux_atol(flux_atol)
    max_flux = 1.0 + atol_f

    if ref.kind == "tar":
        assert ref.tar_path is not None
        _ensure_tar_ref_hydrated(ref)
        fh_ctx: AbstractContextManager[BinaryIO | None] = ref.tar_path.open("rb")
    else:
        fh_ctx = nullcontext(None)

    band_fields = ("psf_j.npy", "psf_k.npy")
    divisors: list[float] = [1.0, 1.0]

    with fh_ctx as fh:
        for start in range(0, n_fields, chunk_size):
            stop = min(start + chunk_size, n_fields)
            expected_count = stop - start
            for band_idx, field_name in enumerate(band_fields):
                raw_chunk = _read_member_npy(
                    ref,
                    field_name,
                    indices=slice(start, stop),
                    out_dtype=np.float64,
                    fh=fh,
                )
                if (
                    raw_chunk.ndim != 3
                    or raw_chunk.shape[0] != expected_count
                    or raw_chunk.shape[1] != raw_chunk.shape[2]
                    or raw_chunk.shape[1] != side
                    or raw_chunk.shape[1] < 1
                ):
                    raise ValueError(
                        f"Expected square [{expected_count}, {side}, {side}] {field_name} slice in {ref}"
                    )
                if not bool(np.isfinite(raw_chunk).all()) or not bool((raw_chunk >= 0.0).all()):
                    raise ValueError(f"PSF stamps in {ref} ({field_name}) must be finite and nonnegative")

                raw_flux = raw_chunk.sum(axis=(-1, -2))
                exceeds_unit = bool((raw_flux > max_flux).any())

                if start == 0:
                    divisors[band_idx] = n_frames_f if exceeds_unit else 1.0
                elif exceeds_unit and divisors[band_idx] == 1.0:
                    scaled_check = raw_chunk / n_frames_f
                    if not bool((scaled_check.sum(axis=(-1, -2)) <= max_flux).all()):
                        raise ValueError(
                            f"Normalized PSF stamp flux in {ref} ({field_name}) exceeds 1.0 + flux_atol; "
                            "verify n_frames and unit-flux scaling"
                        )
                    if n_frames_f != 1.0:
                        scale_delta = 1.0 - 1.0 / n_frames_f
                        for prev_start in range(0, start, chunk_size):
                            prev_stop = min(prev_start + chunk_size, start)
                            prev_raw = _read_member_npy(
                                ref,
                                field_name,
                                indices=slice(prev_start, prev_stop),
                                out_dtype=np.float64,
                                fh=fh,
                            )
                            accum[prev_start:prev_stop, band_idx] -= prev_raw * scale_delta
                    divisors[band_idx] = n_frames_f

                div = divisors[band_idx]
                scaled_chunk = raw_chunk if div == 1.0 else (raw_chunk / div)
                if not bool((scaled_chunk.sum(axis=(-1, -2)) <= max_flux).all()):
                    raise ValueError(
                        f"Normalized PSF stamp flux in {ref} ({field_name}) exceeds 1.0 + flux_atol; "
                        "verify n_frames and unit-flux scaling"
                    )
                accum[start:stop, band_idx] += scaled_chunk


def streaming_mean_psf_baseline(
    records: Sequence[tuple[ExposureLike, float] | ExposureLike],
    *,
    flux_atol: float = 1e-4,
    field_chunk: int = 256,
) -> np.ndarray:
    """Stream step-mean ``[N_fields, 2, S, S]`` J/K PSF baseline stamps in float64 across ``records``."""
    if not records:
        raise ValueError("Cannot compute streaming_mean_psf_baseline from empty exposure records")
    if isinstance(field_chunk, bool) or int(field_chunk) < 1:
        raise ValueError("field_chunk must be a positive integer")
    atol_f = _validate_flux_atol(flux_atol)
    chunk_size = int(field_chunk)

    ref_ids: np.ndarray | None = None
    ref_xy: np.ndarray | None = None
    accum: np.ndarray | None = None

    for entry in records:
        ref = coerce_exposure_ref(entry)
        meta = exposure_meta(ref)
        n_frames = _resolve_exposure_n_frames(ref, meta)

        field_ids, field_xy = exposure_field_catalog(ref)
        if ref_ids is None:
            ref_ids = field_ids.copy()
            ref_xy = field_xy.copy()
        else:
            assert ref_xy is not None
            if not np.array_equal(field_ids, ref_ids) or not np.allclose(
                field_xy, ref_xy, rtol=0.0, atol=1e-6
            ):
                raise ValueError(f"Field grid mismatch across baseline exposures in {ref}")

        j_shape, _ = _member_shape_and_dtype(ref, "psf_j.npy")
        k_shape, _ = _member_shape_and_dtype(ref, "psf_k.npy")
        if (
            len(j_shape) != 3
            or k_shape != j_shape
            or j_shape[0] != len(field_ids)
            or j_shape[1] != j_shape[2]
            or j_shape[1] < 1
        ):
            raise ValueError(f"Expected matching [N_fields, S, S] psf_j.npy and psf_k.npy in {ref}")

        side = int(j_shape[1])
        if accum is None:
            accum = np.zeros((len(field_ids), 2, side, side), dtype=np.float64)
        elif accum.shape != (len(field_ids), 2, side, side):
            raise ValueError(f"PSF stamp shape mismatch across baseline exposures in {ref}")

        _accumulate_exposure_psf_baseline(
            ref,
            accum,
            n_frames=n_frames,
            n_fields=len(field_ids),
            side=side,
            chunk_size=chunk_size,
            flux_atol=atol_f,
        )

    assert accum is not None
    accum /= float(len(records))
    return accum


def accumulate_mean_psf_baseline_shard(
    records: Sequence[tuple[ExposureLike, float] | ExposureLike],
    *,
    pupil_np: np.ndarray,
    ref_field_ids: np.ndarray,
    ref_field_xy: np.ndarray,
    stamp_side: int,
    flux_atol: float = 1e-4,
    field_chunk: int = 256,
) -> tuple[np.ndarray, int]:
    """Accumulate float64 ``[N_fields, 2, S, S]`` step-mean PSF stamp sums and exposure count on a shard.

    Validates each exposure's pupil against ``pupil_np`` (deduplicating indexed ``.tar`` archives by
    ``(tar_path, index_file)`` while always checking standalone directories individually) and enforces
    exact ``(ref_field_ids, ref_field_xy)`` and ``stamp_side`` parity.
    """
    from ultimate_project.optics.propagation import calibrated_amplitude

    if isinstance(field_chunk, bool) or int(field_chunk) < 1:
        raise ValueError("field_chunk must be a positive integer")
    if isinstance(stamp_side, bool) or int(stamp_side) < 2:
        raise ValueError("stamp_side must be an integer >= 2")
    atol_f = _validate_flux_atol(flux_atol)
    chunk_size = int(field_chunk)
    side = int(stamp_side)
    n_fields = int(len(ref_field_ids))

    accum = np.zeros((n_fields, 2, side, side), dtype=np.float64)
    count = 0
    validated_tar_keys: set[tuple[Path, Path]] = set()

    for entry in records:
        ref = coerce_exposure_ref(entry)
        if (
            ref.tar_path is not None
            and ref.index_file is not None
            and ref.index_file.is_file()
            and _has_member(ref, "pupil.npy")
        ):
            dedup_key = (ref.tar_path, ref.index_file)
            if dedup_key not in validated_tar_keys:
                tr_p = calibrated_amplitude(exposure_pupil(ref)).numpy()
                if tr_p.shape != pupil_np.shape or not np.allclose(tr_p, pupil_np, rtol=0.0, atol=1e-7):
                    raise ValueError(f"Training baseline pupil in {ref} differs from evaluation pupil")
                validated_tar_keys.add(dedup_key)
        else:
            tr_p = calibrated_amplitude(exposure_pupil(ref)).numpy()
            if tr_p.shape != pupil_np.shape or not np.allclose(tr_p, pupil_np, rtol=0.0, atol=1e-7):
                raise ValueError(f"Training baseline pupil in {ref} differs from evaluation pupil")

        field_ids, field_xy = exposure_field_catalog(ref)
        if not np.array_equal(field_ids, ref_field_ids) or not np.allclose(
            field_xy, ref_field_xy, rtol=0.0, atol=1e-6
        ):
            raise ValueError(f"Field grid mismatch across baseline exposures in {ref}")

        meta = exposure_meta(ref)
        n_frames = _resolve_exposure_n_frames(ref, meta)

        j_shape, _ = _member_shape_and_dtype(ref, "psf_j.npy")
        k_shape, _ = _member_shape_and_dtype(ref, "psf_k.npy")
        if (
            len(j_shape) != 3
            or k_shape != j_shape
            or j_shape[0] != n_fields
            or j_shape[1] != side
            or j_shape[2] != side
        ):
            raise ValueError(
                f"Expected matching [{n_fields}, {side}, {side}] psf_j.npy and psf_k.npy in {ref}"
            )

        _accumulate_exposure_psf_baseline(
            ref,
            accum,
            n_frames=n_frames,
            n_fields=n_fields,
            side=side,
            chunk_size=chunk_size,
            flux_atol=atol_f,
        )
        count += 1

    return accum, count


def _discover_completed_observation_dirs(observations_root: Path) -> list[Path]:
    root = observations_root.resolve()
    if not root.is_dir():
        raise ValueError(f"Observations root {root} does not exist or is not a directory")
    completed: list[Path] = []
    for marker in sorted(root.rglob("DATASET_COMPLETE")):
        if not marker.is_file():
            continue
        obs_dir = marker.parent
        if (obs_dir / "observation.json").is_file() and (obs_dir / "dataset" / "dataset.json").is_file():
            completed.append(obs_dir.resolve())
    if not completed:
        raise ValueError(
            f"No completed SPECULA observations (DATASET_COMPLETE + observation.json + dataset/dataset.json) "
            f"found under {root}"
        )
    return completed


def _is_intermediate_campaign(campaign: str, obs_json: Mapping[str, Any]) -> bool:
    low = campaign.strip().lower()
    if "intermediate" in low:
        return True
    if "reference" in low:
        return False
    alpha = obs_json.get("interpolation_alpha")
    profiles = obs_json.get("profile_ids")
    return alpha is not None and isinstance(profiles, (list, tuple)) and len(profiles) >= 2


def _allocate_pooled_80_10_10(
    groups: list[list[int]],
    *,
    ensure_nonempty_val_test: bool,
) -> tuple[list[int], list[int], list[int]]:
    """Deterministically assign 80/10/10 across small-cell groups while preserving cell balance."""
    flat = [obs_idx for grp in groups for obs_idx in grp]
    m = len(flat)
    if m == 0:
        return [], [], []
    if m == 1:
        return [flat[0]], [], []
    if m == 2:
        if ensure_nonempty_val_test:
            return [flat[0]], [flat[1]], []
        return [flat[0], flat[1]], [], []

    n_val = int(math.floor(0.10 * m + 0.5))
    n_test = int(math.floor(0.10 * m + 0.5))
    if ensure_nonempty_val_test:
        n_val = max(1, n_val)
        n_test = max(1, n_test)
    while n_val + n_test >= m:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break

    holdout_total = n_val + n_test
    if holdout_total == 0:
        return list(flat), [], []

    # Pick holdout_total evenly spaced slots across the cell-grouped sequence, then alternate val/test.
    if holdout_total == 1:
        chosen_pos = [m - 1]
    else:
        chosen_pos = [
            int(round((i + 0.5) * float(m) / float(holdout_total) - 0.5))
            for i in range(holdout_total)
        ]
        # Deduplicate strictly while keeping in [0, m - 1]
        dedup: list[int] = []
        used: set[int] = set()
        for p in chosen_pos:
            cand = min(max(p, 0), m - 1)
            while cand in used and cand + 1 < m:
                cand += 1
            while cand in used and cand - 1 >= 0:
                cand -= 1
            used.add(cand)
            dedup.append(cand)
        chosen_pos = sorted(dedup)

    val_set: set[int] = set()
    test_set: set[int] = set()
    v_rem = n_val
    t_rem = n_test
    for slot_i, pos in enumerate(chosen_pos):
        if slot_i % 2 == 0:
            if v_rem > 0:
                val_set.add(pos)
                v_rem -= 1
            elif t_rem > 0:
                test_set.add(pos)
                t_rem -= 1
        else:
            if t_rem > 0:
                test_set.add(pos)
                t_rem -= 1
            elif v_rem > 0:
                val_set.add(pos)
                v_rem -= 1

    train_out: list[int] = []
    val_out: list[int] = []
    test_out: list[int] = []
    for pos, obs_idx in enumerate(flat):
        if pos in val_set:
            val_out.append(obs_idx)
        elif pos in test_set:
            test_out.append(obs_idx)
        else:
            train_out.append(obs_idx)
    return train_out, val_out, test_out


def _stratified_split_observations(
    obs_records: list[dict[str, Any]],
    *,
    seed: int = 20261206,
) -> dict[str, list[int]]:
    """Deterministically split observations 80/10/10 across reference cells and intermediate strata."""
    ref_cells: dict[tuple[str, tuple[str, ...], float, float], list[int]] = {}
    inter_pairs: dict[tuple[str, tuple[str, ...]], list[int]] = {}

    for idx, rec in enumerate(obs_records):
        camp = str(rec["campaign"])
        prof_tuple = tuple(str(p) for p in rec["profile_ids"])
        if rec["is_intermediate"]:
            inter_pairs.setdefault((camp, prof_tuple), []).append(idx)
        else:
            z_deg = round(float(rec["zenith_angle_deg"]), 6)
            w_scale = round(float(rec["wind_speed_scale"]), 6)
            ref_cells.setdefault((camp, prof_tuple, z_deg, w_scale), []).append(idx)

    train_obs: list[int] = []
    val_obs: list[int] = []
    test_obs: list[int] = []

    small_ref_groups: list[list[int]] = []
    for cell_i, cell_key in enumerate(sorted(ref_cells)):
        members = sorted(
            ref_cells[cell_key],
            key=lambda i: (int(obs_records[i]["observation_index"]), str(obs_records[i]["run_id"])),
        )
        cell_seed = (int(seed) * 1_000_003 + (cell_i + 1) * 97_531) & 0xFFFF_FFFF_FFFF_FFFF
        rng = np.random.default_rng(cell_seed)
        shuffled = [members[int(p)] for p in rng.permutation(len(members))]
        n_c = len(shuffled)
        if n_c >= 10:
            n_val = max(1, int(round(0.10 * n_c)))
            n_test = max(1, int(round(0.10 * n_c)))
            n_train = n_c - n_val - n_test
            train_obs.extend(shuffled[:n_train])
            val_obs.extend(shuffled[n_train : n_train + n_val])
            test_obs.extend(shuffled[n_train + n_val :])
        else:
            small_ref_groups.append(shuffled)

    inter_tails: list[list[int]] = []
    for pair_i, pair_key in enumerate(sorted(inter_pairs)):
        members = sorted(
            inter_pairs[pair_key],
            key=lambda i: (
                float(obs_records[i]["interpolation_alpha"]),
                int(obs_records[i]["observation_index"]),
                str(obs_records[i]["run_id"]),
            ),
        )
        for s_idx, start in enumerate(range(0, len(members), 10)):
            stratum = members[start : start + 10]
            stratum_seed = (
                int(seed) * 1_000_003 + 500_009 + (pair_i + 1) * 13_337 + s_idx * 701
            ) & 0xFFFF_FFFF_FFFF_FFFF
            rng = np.random.default_rng(stratum_seed)
            shuffled = [stratum[int(p)] for p in rng.permutation(len(stratum))]
            if len(shuffled) == 10:
                train_obs.extend(shuffled[:8])
                val_obs.append(shuffled[8])
                test_obs.append(shuffled[9])
            else:
                inter_tails.append(shuffled)

    if (
        small_ref_groups
        and inter_tails
        and sum(len(g) for g in small_ref_groups) < 10
        and sum(len(g) for g in inter_tails) < 10
    ):
        tr_p, va_p, te_p = _allocate_pooled_80_10_10(
            small_ref_groups + inter_tails,
            ensure_nonempty_val_test=(len(val_obs) == 0 and len(test_obs) == 0),
        )
        train_obs.extend(tr_p)
        val_obs.extend(va_p)
        test_obs.extend(te_p)
    else:
        if small_ref_groups:
            tr_s, va_s, te_s = _allocate_pooled_80_10_10(
                small_ref_groups,
                ensure_nonempty_val_test=(len(val_obs) == 0 and not inter_pairs and not inter_tails),
            )
            train_obs.extend(tr_s)
            val_obs.extend(va_s)
            test_obs.extend(te_s)
        if inter_tails:
            tr_t, va_t, te_t = _allocate_pooled_80_10_10(
                inter_tails,
                ensure_nonempty_val_test=(len(val_obs) == 0 or len(test_obs) == 0),
            )
            train_obs.extend(tr_t)
            val_obs.extend(va_t)
            test_obs.extend(te_t)

    # Final safety guard for tiny N >= 3 fixtures where one holdout split remained empty
    if len(obs_records) >= 3 and (not val_obs or not test_obs) and len(train_obs) >= 2:
        if not val_obs and len(train_obs) >= 2:
            val_obs.append(train_obs.pop())
        if not test_obs and len(train_obs) >= 2:
            test_obs.append(train_obs.pop())

    return {
        "train": sorted(train_obs),
        "val": sorted(val_obs),
        "test": sorted(test_obs),
    }


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _atomic_write_npz_uncompressed(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _read_fh_bytes(fh: BinaryIO, offset: int, size: int, where: str) -> bytes:
    if size == 0:
        return b""
    fh.seek(offset)
    data = fh.read(size)
    if len(data) != size:
        raise ValueError(f"Short read at offset={offset} size={size} in {where}")
    return data


def _read_fh_npy(
    fh: BinaryIO,
    slice_info: TarArraySlice,
    where: str,
    *,
    out_dtype: Any = None,
) -> np.ndarray:
    item_dtype = np.dtype(slice_info.dtype_str)
    target_dtype = item_dtype if out_dtype is None else np.dtype(out_dtype)
    if slice_info.size == 0 or 0 in slice_info.shape:
        return np.empty(slice_info.shape, dtype=target_dtype)
    raw = _read_fh_bytes(fh, slice_info.offset, slice_info.size, where)
    viewed = np.frombuffer(raw, dtype=item_dtype).reshape(slice_info.shape)
    return np.array(viewed, dtype=target_dtype, copy=True, order="C")


def _scan_tar_shard_from_open_fh(
    tar_path: Path,
    fh: BinaryIO,
    file_size: int,
) -> tuple[tuple[str, ...], dict[str, dict[str, TarArraySlice]], dict[str, dict[str, tuple[int, int]]]]:
    lower_name = tar_path.name.lower()
    if any(lower_name.endswith(sfx) for sfx in COMPRESSED_TAR_SUFFIXES):
        raise ValueError(
            f"Compressed tar archive {tar_path} is not supported for zero-untar memmap slicing; "
            "supply uncompressed POSIX .tar shards"
        )
    fh.seek(0)
    magic = fh.read(6)
    if (
        magic.startswith(b"\x1f\x8b")
        or magic.startswith(b"BZh")
        or magic.startswith(b"\xfd7zXZ\x00")
        or magic.startswith(b"\x28\xb5\x2f\xfd")
    ):
        raise ValueError(
            f"Compressed tar archive {tar_path} detected via magic bytes; "
            "supply uncompressed POSIX .tar shards"
        )
    fh.seek(0)
    try:
        with tarfile.open(fileobj=fh, mode="r:") as tf:
            members = tf.getmembers()
    except tarfile.TarError as exc:
        raise ValueError(f"Invalid or compressed tar shard {tar_path}: {exc}") from exc

    sample_order: list[str] = []
    seen_keys: set[str] = set()
    arrays_by_sample: dict[str, dict[str, TarArraySlice]] = {}
    blobs_by_sample: dict[str, dict[str, tuple[int, int]]] = {}

    for member in members:
        if not member.isfile():
            continue
        parsed = _split_tar_member_name(member.name)
        if parsed is None:
            continue
        s_key, field_name = parsed
        off = int(member.offset_data)
        sz = int(member.size)
        if off < 0 or sz < 0 or off + sz > file_size:
            raise ValueError(
                f"Tar member {member.name!r} in {tar_path} exceeds archive bounds ({off}+{sz} > {file_size})"
            )
        if s_key not in seen_keys:
            seen_keys.add(s_key)
            sample_order.append(s_key)
            arrays_by_sample[s_key] = {}
            blobs_by_sample[s_key] = {}

        where = f"{tar_path}#{member.name}"
        if field_name.endswith(".npy"):
            arrays_by_sample[s_key][field_name] = _parse_npy_header_at(fh, off, sz, where)
        else:
            blobs_by_sample[s_key][field_name] = (off, sz)

    if not sample_order:
        raise ValueError(f"Tar shard {tar_path} contains no exposure sample members")
    return tuple(sample_order), arrays_by_sample, blobs_by_sample


def _index_single_observation(
    obs_dir: Path,
    cadence_s: float,
    delay_steps: int,
    modes_arg: int | None,
) -> dict[str, Any]:
    """Scan one completed observation directory using a single open FD per ``.tar`` shard."""
    obs_json = json.loads((obs_dir / "observation.json").read_text(encoding="utf-8"))
    ds_json = json.loads((obs_dir / "dataset" / "dataset.json").read_text(encoding="utf-8"))
    if not isinstance(obs_json, dict) or not isinstance(ds_json, dict):
        raise ValueError(f"Expected JSON objects in observation.json / dataset.json under {obs_dir}")

    raw_run_id = ds_json.get("run_id") or obs_json.get("run_id")
    if raw_run_id is None or isinstance(raw_run_id, bool) or not str(raw_run_id).strip():
        raise ValueError(f"Missing valid run_id in {obs_dir}")
    run_id = str(raw_run_id).strip()

    campaign = str(obs_json.get("campaign") or "reference_profile").strip()
    if not campaign:
        raise ValueError(f"Empty campaign in {obs_dir / 'observation.json'}")
    profile_ids_raw = obs_json.get("profile_ids", ["default"])
    if isinstance(profile_ids_raw, str):
        profile_ids = [profile_ids_raw]
    elif isinstance(profile_ids_raw, Sequence):
        profile_ids = [str(p) for p in profile_ids_raw]
    else:
        raise ValueError(f"Invalid profile_ids in {obs_dir / 'observation.json'}")

    wind_raw = obs_json.get("wind_speed_m_s")
    if isinstance(wind_raw, Sequence) and not isinstance(wind_raw, (str, bytes)):
        winds_f = [float(w) for w in wind_raw]
        if not winds_f or any(not math.isfinite(w) or w < 0.0 for w in winds_f):
            raise ValueError(f"Expected finite nonnegative wind_speed_m_s in {obs_dir / 'observation.json'}")
        max_wind_mps = float(max(winds_f))
    elif wind_raw is not None and not isinstance(wind_raw, bool):
        max_wind_mps = float(wind_raw)
        if not math.isfinite(max_wind_mps) or max_wind_mps < 0.0:
            raise ValueError(f"Invalid wind_speed_m_s={wind_raw!r} in {obs_dir / 'observation.json'}")
    elif "max_wind_mps" in obs_json and not isinstance(obs_json["max_wind_mps"], bool):
        max_wind_mps = float(obs_json["max_wind_mps"])
        if not math.isfinite(max_wind_mps) or max_wind_mps < 0.0:
            raise ValueError(f"Invalid max_wind_mps in {obs_dir / 'observation.json'}")
    else:
        raise ValueError(f"Missing wind_speed_m_s in {obs_dir / 'observation.json'}")

    raw_obs_idx = obs_json.get("observation_index")
    obs_index_override = int(raw_obs_idx) if raw_obs_idx is not None else None
    zenith_deg = float(obs_json.get("zenith_angle_deg", 0.0))
    wind_scale = float(obs_json.get("wind_speed_scale", 1.0))
    alpha_raw = obs_json.get("interpolation_alpha")
    interp_alpha = float(alpha_raw) if alpha_raw is not None else 0.0
    is_inter = _is_intermediate_campaign(campaign, obs_json)

    dataset_dir = obs_dir / "dataset"
    tar_specs = _resolve_dataset_shards(dataset_dir, ds_json)
    if not tar_specs:
        raise ValueError(f"No data-*.tar shards found in {dataset_dir}")

    obs_pupil_f32: np.ndarray | None = None
    obs_pupil_sha256: str | None = None
    obs_pupil_dtype: str | None = None
    obs_illuminated_mask: np.ndarray | None = None
    obs_modes: int | None = int(modes_arg) if modes_arg is not None else None

    obs_phase_sq = 0.0
    obs_phase_cnt = 0
    obs_dm_sq: np.ndarray | None = None
    obs_dm_cnt = 0
    win_counter = 0

    window_entries: list[dict[str, Any]] = []
    long_entries: list[dict[str, Any]] = []
    step_ns = cadence_s * 1e9

    for tar_path, exp_shard_samples, exp_shard_bytes in tar_specs:
        resolved_tar = tar_path.resolve()
        if not resolved_tar.is_file():
            raise FileNotFoundError(f"Shard {tar_path} listed in {dataset_dir / 'dataset.json'} does not exist")
        actual_tar_bytes = int(resolved_tar.stat().st_size)
        if exp_shard_bytes is not None and actual_tar_bytes != exp_shard_bytes:
            raise ValueError(
                f"Shard {resolved_tar} byte size {actual_tar_bytes} != dataset.json bytes={exp_shard_bytes}"
            )
        with resolved_tar.open("rb") as fh:
            s_order, arr_map, blob_map = _scan_tar_shard_from_open_fh(resolved_tar, fh, actual_tar_bytes)
            if exp_shard_samples is not None and len(s_order) != exp_shard_samples:
                raise ValueError(
                    f"Shard {resolved_tar} contains {len(s_order)} samples != dataset.json samples={exp_shard_samples}"
                )
            for s_key in s_order:
                s_arrs = arr_map[s_key]
                s_blobs = blob_map[s_key]
                where_sample = f"{resolved_tar}#{s_key}" if s_key else str(resolved_tar)

                if "meta.json" in s_blobs:
                    m_off, m_sz = s_blobs["meta.json"]
                    meta_raw = _read_fh_bytes(fh, m_off, m_sz, f"{where_sample}#meta.json")
                    meta = json.loads(meta_raw.decode("utf-8"))
                    if not isinstance(meta, dict):
                        raise ValueError(f"Expected JSON object in {where_sample}#meta.json")
                else:
                    meta = {}

                if meta.get("sample_kind") == "long_psf":
                    raise ValueError(
                        f"Window shard {where_sample} unexpectedly contains sample_kind='long_psf'"
                    )
                if "run_id" in meta and meta["run_id"] is not None and str(meta["run_id"]).strip() != run_id:
                    raise ValueError(
                        f"Window {where_sample} meta.json run_id={meta['run_id']!r} != dataset.json {run_id!r}"
                    )

                if "pupil.npy" not in s_arrs:
                    raise ValueError(f"Missing pupil.npy in {where_sample}")
                p_slice = s_arrs["pupil.npy"]
                p_raw_bytes = _read_fh_bytes(fh, p_slice.offset, p_slice.size, where_sample)
                p_sha = hashlib.sha256(p_raw_bytes).hexdigest()
                if obs_pupil_f32 is None:
                    p_arr = np.frombuffer(p_raw_bytes, dtype=np.dtype(p_slice.dtype_str)).reshape(p_slice.shape)
                    p_f32 = _validate_pupil_array(np.array(p_arr, dtype=np.float32, copy=True, order="C"))
                    obs_pupil_f32 = p_f32
                    obs_pupil_sha256 = p_sha
                    obs_pupil_dtype = p_slice.dtype_str
                    obs_illuminated_mask = p_f32 > 0
                elif (
                    p_sha != obs_pupil_sha256
                    or p_slice.dtype_str != obs_pupil_dtype
                    or p_slice.shape != obs_pupil_f32.shape
                ):
                    p_arr = np.frombuffer(p_raw_bytes, dtype=np.dtype(p_slice.dtype_str)).reshape(p_slice.shape)
                    p_f32 = _validate_pupil_array(np.array(p_arr, dtype=np.float32, copy=True, order="C"))
                    if p_f32.shape != obs_pupil_f32.shape or not np.allclose(
                        p_f32, obs_pupil_f32, rtol=0.0, atol=1e-7
                    ):
                        raise ValueError(f"Pupil amplitude mismatch in {where_sample}")

                if "shwfs_frames.npy" not in s_arrs or "dm_commands.npy" not in s_arrs:
                    raise ValueError(f"Missing shwfs_frames.npy or dm_commands.npy in {where_sample}")
                f_shape = s_arrs["shwfs_frames.npy"].shape
                if len(f_shape) != 3 or f_shape[0] < 1:
                    raise ValueError(f"Invalid shwfs_frames.npy shape={f_shape} in {where_sample}")
                n_frames = int(f_shape[0])

                ticks: np.ndarray | None = None
                if "time_ticks.npy" in s_arrs:
                    ticks = _read_fh_npy(fh, s_arrs["time_ticks.npy"], where_sample).reshape(-1)
                    if len(ticks) != n_frames or (
                        n_frames > 1 and not np.allclose(np.diff(ticks), step_ns, rtol=0, atol=0.5)
                    ):
                        raise ValueError(f"Frame times disagree with cadence_s={cadence_s} in {where_sample}")

                if "applied_command_delay_steps" in meta and int(meta["applied_command_delay_steps"]) != delay_steps:  # type: ignore[arg-type]
                    raise ValueError(
                        f"meta.json applied_command_delay_steps={meta['applied_command_delay_steps']} "
                        f"disagrees with configured command_delay_steps={delay_steps} in {where_sample}"
                    )
                if "dm_command_time_ticks.npy" in s_arrs:
                    cmd_ticks = _read_fh_npy(fh, s_arrs["dm_command_time_ticks.npy"], where_sample).reshape(-1)
                    if len(cmd_ticks) != n_frames or not np.isfinite(cmd_ticks).all():
                        raise ValueError(f"Expected {n_frames} finite dm_command_time_ticks in {where_sample}")
                    if n_frames > 1 and not np.allclose(np.diff(cmd_ticks), step_ns, rtol=0, atol=0.5):
                        raise ValueError(f"DM command times disagree with the configured cadence in {where_sample}")
                    if ticks is None:
                        raise ValueError(
                            f"dm_command_time_ticks.npy requires time_ticks.npy to verify command delay in {where_sample}"
                        )
                    if not np.isfinite(ticks).all():
                        raise ValueError(f"Expected {n_frames} finite time_ticks in {where_sample}")
                    expected_lag = delay_steps * step_ns
                    if not np.allclose(ticks - cmd_ticks, expected_lag, rtol=0, atol=0.5):
                        raise ValueError(
                            f"dm_command_time_ticks disagrees with expected {delay_steps}-step ({expected_lag:.0f} ns) "
                            f"delay relative to time_ticks in {where_sample}"
                        )

                dm_arr = _read_fh_npy(fh, s_arrs["dm_commands.npy"], where_sample, out_dtype=np.float64)
                if dm_arr.ndim != 2 or dm_arr.shape[0] != n_frames or dm_arr.shape[1] < 1:
                    raise ValueError(f"Invalid dm_commands.npy shape={dm_arr.shape} in {where_sample}")
                if not np.isfinite(dm_arr).all():
                    raise ValueError(f"Nonfinite dm_commands.npy in {where_sample}")
                if obs_modes is None:
                    obs_modes = int(dm_arr.shape[1])
                elif dm_arr.shape[1] != obs_modes:
                    raise ValueError(
                        f"Inconsistent DM mode count {dm_arr.shape[1]} != {obs_modes} in {where_sample}"
                    )

                w_dm_sq = np.einsum("ij,ij->j", dm_arr, dm_arr, dtype=np.float64)
                obs_dm_sq = w_dm_sq.copy() if obs_dm_sq is None else (obs_dm_sq + w_dm_sq)
                obs_dm_cnt += n_frames

                w_phase_sq = 0.0
                w_phase_cnt = 0
                if "residual_phase.npy" in s_arrs:
                    _validate_phase_metadata(meta, where_sample)
                    ph_slice = s_arrs["residual_phase.npy"]
                    assert obs_pupil_f32 is not None and obs_illuminated_mask is not None
                    if ph_slice.size == 0 or 0 in ph_slice.shape:
                        ph_view: np.ndarray = np.empty(ph_slice.shape, dtype=np.float32)
                    else:
                        ph_raw = _read_fh_bytes(fh, ph_slice.offset, ph_slice.size, where_sample)
                        ph_view = np.frombuffer(ph_raw, dtype=np.dtype(ph_slice.dtype_str)).reshape(ph_slice.shape)
                    if ph_view.ndim != 3 or ph_view.shape != (n_frames, *obs_pupil_f32.shape):
                        raise ValueError(f"Invalid residual_phase.npy shape={ph_view.shape} in {where_sample}")
                    illum_vals = np.asarray(ph_view[:, obs_illuminated_mask], dtype=np.float64)
                    if not np.isfinite(illum_vals).all():
                        raise ValueError(f"Nonfinite residual_phase.npy in {where_sample}")
                    demeaned = illum_vals - illum_vals.mean(axis=-1, keepdims=True)
                    w_phase_sq = float(np.sum(demeaned * demeaned, dtype=np.float64))
                    w_phase_cnt = int(demeaned.size)
                    obs_phase_sq += w_phase_sq
                    obs_phase_cnt += w_phase_cnt

                if "field_ids.npy" in s_arrs and "field_xy_arcsec.npy" in s_arrs:
                    f_ids = _read_fh_npy(fh, s_arrs["field_ids.npy"], where_sample)
                    f_xy = _read_fh_npy(fh, s_arrs["field_xy_arcsec.npy"], where_sample)
                    _validate_field_catalog(f_ids, f_xy, exp_dir=where_sample)

                win_idx_val = (
                    int(meta["window_index"])
                    if ("window_index" in meta and meta["window_index"] is not None)
                    else win_counter
                )
                window_entries.append(
                    {
                        "tar_path": resolved_tar,
                        "sample_key": s_key,
                        "window_index": win_idx_val,
                        "w_phase_sq": w_phase_sq,
                        "w_phase_cnt": w_phase_cnt,
                        "w_dm_sq": w_dm_sq,
                        "n_frames": n_frames,
                        "arrays": s_arrs,
                        "blobs": s_blobs,
                    }
                )
                win_counter += 1

    if "samples" in ds_json and ds_json["samples"] is not None and int(ds_json["samples"]) != len(window_entries):
        raise ValueError(
            f"dataset.json declares samples={ds_json['samples']}, found {len(window_entries)} windows in {dataset_dir}"
        )

    long_dir = dataset_dir / "long_exposures"
    if long_dir.is_dir():
        long_ds_json: Mapping[str, Any] | None = None
        if (long_dir / "dataset.json").is_file():
            loaded_long_ds = json.loads((long_dir / "dataset.json").read_text(encoding="utf-8"))
            if not isinstance(loaded_long_ds, Mapping):
                raise ValueError(f"Expected JSON object in {long_dir / 'dataset.json'}")
            long_ds_json = loaded_long_ds
        long_specs = _resolve_dataset_shards(long_dir, long_ds_json)
        long_sample_total = 0
        for l_tar, exp_l_samples, exp_l_bytes in long_specs:
            resolved_l_tar = l_tar.resolve()
            if not resolved_l_tar.is_file():
                raise FileNotFoundError(f"Shard {l_tar} listed in {long_dir / 'dataset.json'} does not exist")
            actual_l_bytes = int(resolved_l_tar.stat().st_size)
            if exp_l_bytes is not None and actual_l_bytes != exp_l_bytes:
                raise ValueError(
                    f"Long-exposure shard {resolved_l_tar} byte size {actual_l_bytes} != dataset.json bytes={exp_l_bytes}"
                )
            with resolved_l_tar.open("rb") as l_fh:
                l_order, l_arr_map, l_blob_map = _scan_tar_shard_from_open_fh(resolved_l_tar, l_fh, actual_l_bytes)
                if exp_l_samples is not None and len(l_order) != exp_l_samples:
                    raise ValueError(
                        f"Long-exposure shard {resolved_l_tar} contains {len(l_order)} samples != dataset.json samples={exp_l_samples}"
                    )
                for l_key in l_order:
                    l_arrs = l_arr_map[l_key]
                    l_blobs = l_blob_map[l_key]
                    where_long = f"{resolved_l_tar}#{l_key}" if l_key else str(resolved_l_tar)
                    if "meta.json" in l_blobs:
                        lm_off, lm_sz = l_blobs["meta.json"]
                        l_meta_raw = _read_fh_bytes(l_fh, lm_off, lm_sz, f"{where_long}#meta.json")
                        l_meta = json.loads(l_meta_raw.decode("utf-8"))
                        if not isinstance(l_meta, dict):
                            raise ValueError(f"Expected JSON object in {where_long}#meta.json")
                    else:
                        l_meta = {}
                    if "sample_kind" in l_meta and l_meta["sample_kind"] != "long_psf":
                        raise ValueError(
                            f"Expected sample_kind='long_psf' in {where_long}, got {l_meta['sample_kind']!r}"
                        )
                    if not {"field_ids.npy", "field_xy_arcsec.npy", "psf_j.npy", "psf_k.npy"}.issubset(l_arrs):
                        raise ValueError(f"Incomplete long_exposures entry {where_long}")
                    long_entries.append(
                        {
                            "tar_path": resolved_l_tar,
                            "sample_key": l_key,
                            "arrays": l_arrs,
                            "blobs": l_blobs,
                        }
                    )
                    long_sample_total += 1
        if (
            long_ds_json is not None
            and "samples" in long_ds_json
            and long_ds_json["samples"] is not None
            and int(long_ds_json["samples"]) != long_sample_total
        ):
            raise ValueError(
                f"long_exposures/dataset.json declares samples={long_ds_json['samples']}, "
                f"found {long_sample_total} in {long_dir}"
            )

    assert obs_pupil_f32 is not None and obs_pupil_sha256 is not None and obs_modes is not None and obs_dm_sq is not None
    return {
        "obs_dir": obs_dir,
        "run_id": run_id,
        "campaign": campaign,
        "is_intermediate": is_inter,
        "profile_ids": profile_ids,
        "obs_index_override": obs_index_override,
        "zenith_angle_deg": zenith_deg,
        "wind_speed_scale": wind_scale,
        "interpolation_alpha": interp_alpha,
        "max_wind_mps": max_wind_mps,
        "phase_sum_sq": obs_phase_sq,
        "phase_pixel_count": obs_phase_cnt,
        "dm_sum_sq": obs_dm_sq,
        "dm_frame_count": obs_dm_cnt,
        "pupil_f32": obs_pupil_f32,
        "pupil_sha256": obs_pupil_sha256,
        "modes": obs_modes,
        "window_entries": window_entries,
        "long_entries": long_entries,
    }


def run_psfr_index(args: Any) -> dict[str, Any]:
    """Scan completed SPECULA observation ``.tar`` trees without untarring and emit splits + byte-offset index."""
    obs_root = Path(args.observations_root).resolve()
    output_dir = Path(getattr(args, "output_dir", "specula_index")).resolve()
    seed = int(getattr(args, "seed", 20261206))
    cadence_s = float(getattr(args, "cadence_s", 0.002))
    delay_steps = int(getattr(args, "command_delay_steps", 1))
    modes_arg = getattr(args, "modes", None)
    raw_workers = getattr(args, "num_workers", 1)
    num_workers = 1 if raw_workers is None else int(raw_workers)

    if not math.isfinite(cadence_s) or cadence_s <= 0.0:
        raise ValueError("cadence-s must be finite and positive")
    if isinstance(getattr(args, "command_delay_steps", 1), bool) or delay_steps < 0:
        raise ValueError("command-delay-steps must be nonnegative")
    if modes_arg is not None and (isinstance(modes_arg, bool) or int(modes_arg) < 1):
        raise ValueError("modes must be a positive integer")
    if isinstance(raw_workers, bool) or num_workers < 1:
        raise ValueError("num-workers must be a positive integer")

    obs_dirs = _discover_completed_observation_dirs(obs_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_obs_total = len(obs_dirs)
    effective_workers = min(num_workers, n_obs_total)
    inferred_modes_init: int | None = int(modes_arg) if modes_arg is not None else None
    progress_every = max(1, n_obs_total // 20) if n_obs_total >= 20 else 0

    ordered_results: list[dict[str, Any] | None] = [None] * n_obs_total
    if effective_workers <= 1:
        for idx, obs_dir in enumerate(obs_dirs):
            ordered_results[idx] = _index_single_observation(
                obs_dir, cadence_s, delay_steps, inferred_modes_init
            )
            done = idx + 1
            if progress_every and (done % progress_every == 0 or done == n_obs_total):
                print(f"[psfr index] Scanned {done}/{n_obs_total} observations", file=sys.stderr, flush=True)
    else:
        print(
            f"[psfr index] Scanning {n_obs_total} observations with num_workers={effective_workers} ...",
            file=sys.stderr,
            flush=True,
        )
        mp_ctx = multiprocessing.get_context("spawn")
        ex = concurrent.futures.ProcessPoolExecutor(max_workers=effective_workers, mp_context=mp_ctx)
        future_to_idx = {
            ex.submit(_index_single_observation, obs_dir, cadence_s, delay_steps, inferred_modes_init): idx
            for idx, obs_dir in enumerate(obs_dirs)
        }
        done = 0
        try:
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                ordered_results[idx] = fut.result()
                done += 1
                if progress_every and (done % progress_every == 0 or done == n_obs_total):
                    print(f"[psfr index] Scanned {done}/{n_obs_total} observations", file=sys.stderr, flush=True)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)

    obs_records: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()

    shard_paths_rel: list[str] = []
    shard_index_map: dict[Path, int] = {}
    field_names: list[str] = []
    field_name_map: dict[str, int] = {}
    dtype_strs: list[str] = [""]
    dtype_str_map: dict[str, int] = {"": 0}

    def _intern_shard(p: Path) -> int:
        rp = p.resolve()
        if rp not in shard_index_map:
            shard_index_map[rp] = len(shard_paths_rel)
            shard_paths_rel.append(os.path.relpath(rp, output_dir))
        return shard_index_map[rp]

    def _intern_field(fn: str) -> int:
        if fn not in field_name_map:
            field_name_map[fn] = len(field_names)
            field_names.append(fn)
        return field_name_map[fn]

    def _intern_dtype(ds: str) -> int:
        if ds not in dtype_str_map:
            dtype_str_map[ds] = len(dtype_strs)
            dtype_strs.append(ds)
        return dtype_str_map[ds]

    ref_pupil_f32: np.ndarray | None = None
    ref_pupil_sha256: str | None = None
    inferred_modes: int | None = inferred_modes_init

    sample_shard_idx: list[int] = []
    sample_keys: list[str] = []
    sample_obs_idx: list[int] = []
    sample_is_long_psf: list[int] = []
    sample_window_index: list[int] = []
    window_phase_sum_sq: list[float] = []
    window_phase_pixel_count: list[int] = []
    window_dm_sum_sq: list[np.ndarray] = []
    window_dm_frame_count: list[int] = []
    sample_member_start: list[int] = [0]

    member_field_idx: list[int] = []
    member_offset: list[int] = []
    member_size: list[int] = []
    member_dtype_idx: list[int] = []
    member_ndim: list[int] = []
    member_shape: list[tuple[int, int, int, int]] = []

    obs_window_sample_indices: list[list[int]] = []

    def _append_sample_members(
        arrs: Mapping[str, TarArraySlice],
        blobs: Mapping[str, tuple[int, int]],
    ) -> None:
        for fn in sorted(arrs):
            sl = arrs[fn]
            if len(sl.shape) > 4:
                raise ValueError(f"Unsupported >4D array {fn} shape={sl.shape}")
            padded_shape = (*sl.shape, *([0] * (4 - len(sl.shape))))
            member_field_idx.append(_intern_field(fn))
            member_offset.append(int(sl.offset))
            member_size.append(int(sl.size))
            member_dtype_idx.append(_intern_dtype(sl.dtype_str))
            member_ndim.append(len(sl.shape))
            member_shape.append((padded_shape[0], padded_shape[1], padded_shape[2], padded_shape[3]))
        for fn in sorted(blobs):
            off, sz = blobs[fn]
            member_field_idx.append(_intern_field(fn))
            member_offset.append(int(off))
            member_size.append(int(sz))
            member_dtype_idx.append(0)
            member_ndim.append(-1)
            member_shape.append((0, 0, 0, 0))
        sample_member_start.append(len(member_field_idx))

    for obs_slot, raw_res in enumerate(ordered_results):
        assert raw_res is not None
        obs_dir = raw_res["obs_dir"]
        run_id = raw_res["run_id"]
        if run_id in seen_run_ids:
            raise ValueError(f"Duplicate SPECULA run_id={run_id!r} across observations ({obs_dir})")
        seen_run_ids.add(run_id)

        p_f32 = raw_res["pupil_f32"]
        p_sha = raw_res["pupil_sha256"]
        if ref_pupil_f32 is None:
            ref_pupil_f32 = p_f32
            ref_pupil_sha256 = p_sha
        elif (
            p_sha != ref_pupil_sha256
            or p_f32.shape != ref_pupil_f32.shape
        ):
            if p_f32.shape != ref_pupil_f32.shape or not np.allclose(
                p_f32, ref_pupil_f32, rtol=0.0, atol=1e-7
            ):
                raise ValueError(f"Pupil amplitude mismatch in {obs_dir}")

        obs_modes = int(raw_res["modes"])
        if inferred_modes is None:
            inferred_modes = obs_modes
        elif obs_modes != inferred_modes:
            raise ValueError(f"Inconsistent DM mode count {obs_modes} != {inferred_modes} in {obs_dir}")

        obs_win_indices: list[int] = []
        for win_entry in raw_res["window_entries"]:
            shard_i = _intern_shard(win_entry["tar_path"])
            s_global_idx = len(sample_keys)
            sample_shard_idx.append(shard_i)
            sample_keys.append(win_entry["sample_key"])
            sample_obs_idx.append(obs_slot)
            sample_is_long_psf.append(0)
            sample_window_index.append(int(win_entry["window_index"]))
            window_phase_sum_sq.append(float(win_entry["w_phase_sq"]))
            window_phase_pixel_count.append(int(win_entry["w_phase_cnt"]))
            window_dm_sum_sq.append(win_entry["w_dm_sq"])
            window_dm_frame_count.append(int(win_entry["n_frames"]))
            _append_sample_members(win_entry["arrays"], win_entry["blobs"])
            obs_win_indices.append(s_global_idx)

        for long_entry in raw_res["long_entries"]:
            l_shard_i = _intern_shard(long_entry["tar_path"])
            sample_shard_idx.append(l_shard_i)
            sample_keys.append(long_entry["sample_key"])
            sample_obs_idx.append(obs_slot)
            sample_is_long_psf.append(1)
            sample_window_index.append(-1)
            window_phase_sum_sq.append(0.0)
            window_phase_pixel_count.append(0)
            window_dm_sum_sq.append(np.zeros(inferred_modes, dtype=np.float64))
            window_dm_frame_count.append(0)
            _append_sample_members(long_entry["arrays"], long_entry["blobs"])

        obs_index_num = (
            int(raw_res["obs_index_override"])
            if raw_res["obs_index_override"] is not None
            else obs_slot
        )
        obs_records.append(
            {
                "obs_dir": obs_dir,
                "run_id": run_id,
                "campaign": raw_res["campaign"],
                "is_intermediate": raw_res["is_intermediate"],
                "profile_ids": raw_res["profile_ids"],
                "observation_index": obs_index_num,
                "zenith_angle_deg": raw_res["zenith_angle_deg"],
                "wind_speed_scale": raw_res["wind_speed_scale"],
                "interpolation_alpha": raw_res["interpolation_alpha"],
                "max_wind_mps": raw_res["max_wind_mps"],
                "phase_sum_sq": raw_res["phase_sum_sq"],
                "phase_pixel_count": raw_res["phase_pixel_count"],
                "dm_sum_sq": raw_res["dm_sum_sq"],
                "dm_frame_count": raw_res["dm_frame_count"],
            }
        )
        obs_window_sample_indices.append(obs_win_indices)

    assert ref_pupil_f32 is not None and ref_pupil_sha256 is not None and inferred_modes is not None
    splits = _stratified_split_observations(obs_records, seed=seed)

    index_path = output_dir / INDEX_FILENAME
    npz_arrays: dict[str, np.ndarray] = {
        "run_id": np.asarray([r["run_id"] for r in obs_records]),
        "campaign": np.asarray([r["campaign"] for r in obs_records]),
        "max_wind_mps": np.asarray([r["max_wind_mps"] for r in obs_records], dtype=np.float64),
        "phase_sum_sq": np.asarray([r["phase_sum_sq"] for r in obs_records], dtype=np.float64),
        "phase_pixel_count": np.asarray([r["phase_pixel_count"] for r in obs_records], dtype=np.int64),
        "dm_sum_sq": np.stack([r["dm_sum_sq"] for r in obs_records], axis=0).astype(np.float64),
        "dm_frame_count": np.asarray([r["dm_frame_count"] for r in obs_records], dtype=np.int64),
        "pupil": ref_pupil_f32.astype(np.float32),
        "pupil_sha256": np.asarray(ref_pupil_sha256),
        "indexed_cadence_s": np.asarray(cadence_s, dtype=np.float64),
        "indexed_command_delay_steps": np.asarray(delay_steps, dtype=np.int64),
        "shard_paths": np.asarray(shard_paths_rel),
        "field_names": np.asarray(field_names),
        "dtype_strs": np.asarray(dtype_strs),
        "sample_shard_idx": np.asarray(sample_shard_idx, dtype=np.int32),
        "sample_keys": np.asarray(sample_keys),
        "sample_obs_idx": np.asarray(sample_obs_idx, dtype=np.int32),
        "sample_is_long_psf": np.asarray(sample_is_long_psf, dtype=np.uint8),
        "sample_window_index": np.asarray(sample_window_index, dtype=np.int32),
        "window_phase_sum_sq": np.asarray(window_phase_sum_sq, dtype=np.float64),
        "window_phase_pixel_count": np.asarray(window_phase_pixel_count, dtype=np.int64),
        "window_dm_sum_sq": np.stack(window_dm_sum_sq, axis=0).astype(np.float64),
        "window_dm_frame_count": np.asarray(window_dm_frame_count, dtype=np.int64),
        "sample_member_start": np.asarray(sample_member_start, dtype=np.int64),
        "member_field_idx": np.asarray(member_field_idx, dtype=np.int16),
        "member_offset": np.asarray(member_offset, dtype=np.int64),
        "member_size": np.asarray(member_size, dtype=np.int64),
        "member_dtype_idx": np.asarray(member_dtype_idx, dtype=np.int16),
        "member_ndim": np.asarray(member_ndim, dtype=np.int8),
        "member_shape": np.asarray(member_shape, dtype=np.int64),
    }
    _atomic_write_npz_uncompressed(index_path, npz_arrays)

    csv_columns = (
        "exposure_dir",
        "tar_path",
        "sample_key",
        "run_id",
        "campaign",
        "window_index",
        "max_wind_mps",
        "index_file",
    )
    split_window_counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        rows: list[dict[str, Any]] = []
        for obs_i in splits[split_name]:
            obs_rec = obs_records[obs_i]
            for s_idx in obs_window_sample_indices[obs_i]:
                rel_tar = shard_paths_rel[sample_shard_idx[s_idx]]
                s_key = sample_keys[s_idx]
                exp_spec = f"{rel_tar}#{s_key}" if s_key else rel_tar
                rows.append(
                    {
                        "exposure_dir": exp_spec,
                        "tar_path": rel_tar,
                        "sample_key": s_key,
                        "run_id": obs_rec["run_id"],
                        "campaign": obs_rec["campaign"],
                        "window_index": sample_window_index[s_idx],
                        "max_wind_mps": f"{obs_rec['max_wind_mps']:.10g}",
                        "index_file": INDEX_FILENAME,
                    }
                )
        _atomic_write_csv(output_dir / f"{split_name}.csv", csv_columns, rows)
        split_window_counts[split_name] = len(rows)

    summary = {
        "observations_root": str(obs_root),
        "output_dir": str(output_dir),
        "index_file": str(index_path),
        "seed": seed,
        "num_observations": len(obs_records),
        "split_observations": {k: len(v) for k, v in splits.items()},
        "split_windows": split_window_counts,
        "num_long_psf_samples": int(sum(sample_is_long_psf)),
        "pupil_sha256": ref_pupil_sha256,
        "modes": inferred_modes,
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFF_FFFF_FFFF_FFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFF_FFFF_FFFF_FFFF
    return (z ^ (z >> 31)) & 0xFFFF_FFFF_FFFF_FFFF


def fold_sample_seed(base_seed: int, epoch: int, sample_index: int) -> int:
    """Deterministically fold ``(base_seed, epoch, sample_index)`` into a 63-bit nonnegative RNG seed."""
    h = _splitmix64(int(base_seed) & 0xFFFF_FFFF_FFFF_FFFF)
    h = _splitmix64(h ^ ((int(epoch) * 0x517CC1B727220A95) & 0xFFFF_FFFF_FFFF_FFFF))
    h = _splitmix64(h ^ ((int(sample_index) * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF))
    return int(h & 0x7FFF_FFFF_FFFF_FFFF)


def subsample_validation_records(
    val_records: Sequence[Any],
    val_windows_per_obs: int | None,
) -> list[Any]:
    """Deterministically select ``K`` evenly spaced windows per ``run_id`` (preserving singleton ``None`` runs)."""
    if val_windows_per_obs is None:
        return list(val_records)
    if isinstance(val_windows_per_obs, bool) or int(val_windows_per_obs) < 1:
        raise ValueError("val_windows_per_obs must be a positive integer")
    k = int(val_windows_per_obs)

    group_order: list[str] = []
    groups: dict[str, list[tuple[int, Any]]] = {}
    for pos, item in enumerate(val_records):
        rid = exposure_run_id(item)
        g_key = f"run:{rid}" if rid is not None else f"singleton:{pos}"
        if g_key not in groups:
            group_order.append(g_key)
            groups[g_key] = []
        groups[g_key].append((pos, item))

    selected_out: list[Any] = []
    for g_key in group_order:
        entries = groups[g_key]
        if len(entries) > 1:
            entries = sorted(
                entries,
                key=lambda pair: exposure_window_sort_key(pair[1], pair[0]),
            )
        items = [pair[1] for pair in entries]
        m = len(items)
        if k >= m:
            selected_out.extend(items)
        elif k == 1:
            selected_out.append(items[0])
        else:
            chosen_idx = [int(round(i * float(m - 1) / float(k - 1))) for i in range(k)]
            selected_out.extend(items[idx] for idx in chosen_idx)
    return selected_out


def resolve_specula_num_workers(num_workers: int | None, device: torch.device | str) -> int:
    """Resolve DataLoader ``num_workers`` (default ``2`` on CUDA, ``0`` on CPU/MPS)."""
    if num_workers is None:
        dev_type = torch.device(device).type
        return 2 if dev_type == "cuda" else 0
    if isinstance(num_workers, bool) or int(num_workers) < 0:
        raise ValueError("num-workers must be a nonnegative integer")
    return int(num_workers)


def _to_numpy_tree(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu().numpy()
    if isinstance(obj, dict):
        return {k: _to_numpy_tree(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_numpy_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_to_numpy_tree(x) for x in obj]
    return obj


def _to_tensor_tree(obj: Any, *, pin: bool = False) -> Any:
    if isinstance(obj, np.ndarray):
        t = torch.from_numpy(obj)
        return t.pin_memory() if pin else t
    if torch.is_tensor(obj):
        return obj.pin_memory() if (pin and obj.device.type == "cpu" and not obj.is_pinned()) else obj
    if isinstance(obj, dict):
        return {k: _to_tensor_tree(v, pin=pin) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_tensor_tree(x, pin=pin) for x in obj)
    if isinstance(obj, list):
        return [_to_tensor_tree(x, pin=pin) for x in obj]
    return obj


class _WorkerNumpyBridgeDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """Top-level spawn-picklable wrapper serializing worker outputs as NumPy arrays (zero /dev/shm usage)."""

    def __init__(self, inner: torch.utils.data.Dataset[dict[str, Any]]) -> None:
        self.inner = inner

    def __len__(self) -> int:
        return len(self.inner)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return _to_numpy_tree(self.inner[idx])


def _collate_single_exposure(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Top-level picklable single-exposure collate function keeping worker payloads as NumPy over IPC."""
    if len(batch) != 1:
        raise ValueError(f"Expected batch_size=1 exposure batch, got {len(batch)}")
    return batch[0]


class _TensorizeDataLoaderIter:
    """Main-process iterator converting worker NumPy trees to (optionally CUDA-pinned) PyTorch tensors."""

    def __init__(self, inner_iter: Any, *, pin_cuda: bool) -> None:
        self._inner = inner_iter
        self._pin_cuda = pin_cuda

    def __iter__(self) -> _TensorizeDataLoaderIter:
        return self

    def __next__(self) -> dict[str, Any]:
        raw = next(self._inner)
        return _to_tensor_tree(raw, pin=self._pin_cuda)


class SpeculaDataLoader(torch.utils.data.DataLoader[dict[str, Any]]):
    """PyTorch DataLoader subclass avoiding worker POSIX shm_open while preserving CUDA ``pin_memory``."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset[dict[str, Any]],
        *,
        num_workers: int = 0,
        pin_cuda: bool = False,
    ) -> None:
        self._pin_cuda = bool(pin_cuda)
        wrapped: torch.utils.data.Dataset[dict[str, Any]] = (
            _WorkerNumpyBridgeDataset(dataset) if num_workers > 0 else dataset
        )
        kwargs: dict[str, Any] = {
            "batch_size": 1,
            "shuffle": False,
            "num_workers": int(num_workers),
            # Pinning happens on converted tensors in main process when num_workers > 0 to avoid worker shm_open
            "pin_memory": bool(pin_cuda) if num_workers == 0 else False,
            "collate_fn": _collate_single_exposure,
            "persistent_workers": False,
        }
        if num_workers > 0:
            kwargs["prefetch_factor"] = 2
        super().__init__(wrapped, **kwargs)
        if pin_cuda:
            self.pin_memory = True

    def __iter__(self) -> Any:  # type: ignore[override]
        base_iter = super().__iter__()
        if self.num_workers == 0:
            return base_iter
        return _TensorizeDataLoaderIter(base_iter, pin_cuda=self._pin_cuda)


class SpeculaPretrainDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """Map-style MultiMAE exposure dataset with worker-count-invariant ``(seed, epoch, sample_index)`` masks."""

    def __init__(
        self,
        records: Sequence[tuple[ExposureLike, float]],
        pupil: np.ndarray | torch.Tensor,
        names: Sequence[str],
        modes: int,
        *,
        command_tokens: int = 12,
        patch_grid: int = 32,
        subaperture_pitch_m: float = 0.24757,
        cadence_s: float = 0.002,
        command_delay_steps: int = 1,
        mask_fraction: float = 0.75,
        source_dropout: float = 0.15,
        max_targets: int = 256,
        seed: int = 19,
        epoch: int = 0,
        indices: Sequence[int] | None = None,
    ) -> None:
        from ultimate_project.models.psfr import illuminated_subapertures
        from ultimate_project.optics.propagation import calibrated_amplitude

        self.records: tuple[tuple[ExposureSampleRef, float], ...] = tuple(
            (coerce_exposure_ref(p), float(w)) for p, w in records
        )
        self.pupil = _validate_pupil_array(pupil)
        query_pupil = calibrated_amplitude(self.pupil)
        self.active_subaps_tuple: tuple[int, ...] = tuple(
            int(x) for x in illuminated_subapertures(query_pupil, int(patch_grid)).cpu().tolist()
        )
        self.names = tuple(str(n) for n in names)
        self.modes = int(modes)
        self.command_tokens = int(command_tokens)
        self.patch_grid = int(patch_grid)
        self.subaperture_pitch_m = float(subaperture_pitch_m)
        self.cadence_s = float(cadence_s)
        self.command_delay_steps = int(command_delay_steps)
        self.mask_fraction = float(mask_fraction)
        self.source_dropout = float(source_dropout)
        self.max_targets = int(max_targets)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.indices: tuple[int, ...] = (
            tuple(int(i) for i in indices) if indices is not None else tuple(range(len(self.records)))
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from ultimate_project.models.psfr_pretrain import (
            partition_readings,
            sample_modality_counts,
            sample_wind_tubes,
        )

        sample_index = int(self.indices[idx])
        ref, speed = self.records[sample_index]
        frames = exposure_frames(ref, self.pupil, self.cadence_s)  # [1, T, H, W] CPU float32
        t_len = int(frames.shape[1])
        readings = exposure_readings(
            ref,
            self.names,
            self.modes,
            t_len,
            cadence_s=self.cadence_s,
            delay_steps=self.command_delay_steps,
        )
        commands = batch_tensor(readings.pop("dm")[0], "cpu")
        telemetry: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            name: (batch_tensor(vals, "cpu"), batch_tensor(ts, "cpu"))  # type: ignore[arg-type]
            for name, (vals, ts) in readings.items()
        }

        step_seed = fold_sample_seed(self.seed, self.epoch, sample_index)
        gen = torch.Generator(device="cpu").manual_seed(step_seed)

        sizes: dict[str, tuple[int, int]] = {"dm": (t_len, self.command_tokens)}
        sources_for_part: dict[str, torch.Tensor] = {"dm": commands}
        for name in self.names:
            if name in telemetry:
                vals_t, _ = telemetry[name]
                sizes[name] = (int(vals_t.shape[1]), 1)
                sources_for_part[name] = vals_t

        active_subaps = torch.tensor(self.active_subaps_tuple, dtype=torch.long)
        spots_vis, counts = sample_modality_counts(
            int(active_subaps.numel()),
            t_len,
            sizes,
            self.mask_fraction,
            self.source_dropout,
            "cpu",
            gen,
        )
        tube_mask = sample_wind_tubes(
            active_subaps,
            t_len,
            torch.tensor([float(speed)], dtype=torch.float32),
            self.subaperture_pitch_m,
            self.cadence_s,
            1.0 - float(spots_vis) / float(active_subaps.numel()),
            self.max_targets,
            gen,
        )
        vis_rows: dict[str, torch.Tensor] = {}
        hid_rows: dict[str, torch.Tensor] = {}
        for name, src_tensor in sources_for_part.items():
            keep, hide = partition_readings(src_tensor, counts[name], gen)
            vis_rows[name] = keep
            hid_rows[name] = hide

        return {
            "sample_index": sample_index,
            "step_seed": step_seed,
            "max_wind_mps": float(speed),
            "frames": frames,
            "commands": commands,
            "telemetry": telemetry,
            "mask": {
                "visible": tube_mask.visible,
                "target_frames": tube_mask.target_frames,
                "target_patches": tube_mask.target_patches,
                "tube_frames": tube_mask.tube_frames,
                "visible_rows": vis_rows,
                "hidden_rows": hid_rows,
            },
        }


class SpeculaSupervisedDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """Map-style supervised exposure dataset with worker-count-invariant ``(seed, epoch, sample_index)`` query draws."""

    def __init__(
        self,
        records: Sequence[ExposureLike],
        pupil: np.ndarray | torch.Tensor,
        names: Sequence[str],
        modes: int,
        *,
        cadence_s: float = 0.002,
        command_delay_steps: int = 1,
        command_mode: str = "real",
        mode: Literal["train", "val"] = "train",
        num_fields: int = 16,
        seed: int = 19,
        epoch: int = 0,
        indices: Sequence[int] | None = None,
        flux_atol: float = 1e-4,
    ) -> None:
        if mode not in ("train", "val"):
            raise ValueError(f"Unsupported SpeculaSupervisedDataset mode {mode!r}; expected 'train' or 'val'")
        self.records: tuple[ExposureSampleRef, ...] = tuple(coerce_exposure_ref(r) for r in records)
        self.pupil = _validate_pupil_array(pupil)
        self.names = tuple(str(n) for n in names)
        self.modes = int(modes)
        self.cadence_s = float(cadence_s)
        self.command_delay_steps = int(command_delay_steps)
        self.command_mode = str(command_mode)
        self.mode: Literal["train", "val"] = mode
        self.num_fields = int(num_fields)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.flux_atol = float(flux_atol)
        self.indices: tuple[int, ...] = (
            tuple(int(i) for i in indices) if indices is not None else tuple(range(len(self.records)))
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_index = int(self.indices[idx])
        ref = self.records[sample_index]
        frames = exposure_frames(ref, self.pupil, self.cadence_s)
        t_len = int(frames.shape[1])
        readings = exposure_readings(
            ref,
            self.names,
            self.modes,
            t_len,
            cadence_s=self.cadence_s,
            delay_steps=self.command_delay_steps,
        )
        commands = batch_tensor(readings.pop("dm")[0], "cpu")
        if self.command_mode == "zero":
            commands = torch.zeros_like(commands)
        telemetry: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            name: (batch_tensor(vals, "cpu"), batch_tensor(ts, "cpu"))  # type: ignore[arg-type]
            for name, (vals, ts) in readings.items()
        }

        step_seed = fold_sample_seed(self.seed, self.epoch, sample_index)
        field_ids, field_xy = exposure_field_catalog(ref)
        if self.mode == "val":
            selected_fields = select_stratified_field_indices(field_ids, field_xy, self.num_fields)
            target_phase, queries, target_stamps = exposure_phase_and_psf_queries(
                ref,
                self.pupil,
                mode="val",
                num_fields=self.num_fields,
                device="cpu",
                frames_expected=t_len,
                flux_atol=self.flux_atol,
            )
        else:
            selected_fields = sample_training_field_indices(
                field_ids,
                self.num_fields,
                generator=torch.Generator(device="cpu").manual_seed(step_seed),
            )
            target_phase, queries, target_stamps = exposure_phase_and_psf_queries(
                ref,
                self.pupil,
                mode="train",
                num_fields=self.num_fields,
                generator=torch.Generator(device="cpu").manual_seed(step_seed),
                device="cpu",
                frames_expected=t_len,
                flux_atol=self.flux_atol,
            )

        return {
            "sample_index": sample_index,
            "step_seed": step_seed,
            "field_indices": torch.from_numpy(selected_fields),
            "frames": frames,
            "commands": commands,
            "telemetry": telemetry,
            "target_phase": target_phase,
            "queries": queries,
            "target_stamps": target_stamps,
        }


class SpeculaEvalDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """Map-style evaluation dataset opening each indexed ``.tar`` shard at most once per window."""

    def __init__(
        self,
        records: Sequence[ExposureLike],
        pupil: np.ndarray | torch.Tensor,
        *,
        include_model_inputs: bool = True,
        telemetry_names: Sequence[str] = (),
        modes: int = 702,
        cadence_s: float = 0.002,
        command_delay_steps: int = 1,
        command_mode: str = "real",
        pupil_diameter_px: int | None = None,
        fft_size: int = 512,
        diameter_m: float | None = None,
        indices: Sequence[int] | None = None,
        flux_atol: float = 1e-4,
    ) -> None:
        from ultimate_project.optics import SUBARU_DIAMETER_M
        from ultimate_project.optics.propagation import calibrated_amplitude

        self.records: tuple[ExposureSampleRef, ...] = tuple(coerce_exposure_ref(r) for r in records)
        self.pupil = calibrated_amplitude(pupil).detach().cpu().numpy()
        self.include_model_inputs = bool(include_model_inputs)
        self.telemetry_names: tuple[str, ...] = tuple(str(n) for n in telemetry_names)
        self.modes = int(modes)
        self.cadence_s = float(cadence_s)
        self.command_delay_steps = int(command_delay_steps)
        self.command_mode = str(command_mode)
        self.pupil_diameter_px = (
            int(self.pupil.shape[0]) if pupil_diameter_px is None else int(pupil_diameter_px)
        )
        self.fft_size = int(fft_size)
        self.diameter_m = float(SUBARU_DIAMETER_M) if diameter_m is None else float(diameter_m)
        self.flux_atol = float(flux_atol)
        self.indices: tuple[int, ...] = (
            tuple(int(i) for i in indices) if indices is not None else tuple(range(len(self.records)))
        )

        if self.command_delay_steps < 0:
            raise ValueError("command_delay_steps must be nonnegative")
        if self.command_mode not in ("real", "zero"):
            raise ValueError(f"Unsupported command_mode={self.command_mode!r}; expected 'real' or 'zero'")
        if not (math.isfinite(self.cadence_s) and self.cadence_s > 0.0):
            raise ValueError("cadence_s must be finite and positive")
        if self.pupil_diameter_px < 1 or self.fft_size < 1:
            raise ValueError("pupil_diameter_px and fft_size must be positive")
        if not (math.isfinite(self.diameter_m) and self.diameter_m > 0.0):
            raise ValueError("diameter_m must be finite and positive")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from ultimate_project.optics.propagation import calibrated_amplitude
        from ultimate_project.training.psfr_losses import normalize_psf_stamps

        exp_idx = int(self.indices[idx])
        ref = self.records[exp_idx]

        if ref.kind == "tar":
            assert ref.tar_path is not None
            _ensure_tar_ref_hydrated(ref)
            fh_ctx: AbstractContextManager[BinaryIO | None] = ref.tar_path.open("rb")
        else:
            fh_ctx = nullcontext(None)

        with fh_ctx as fh:
            # 1. Validate calibrated pupil parity (reusing indexed obs_stats_and_offsets.npz pupil without extra .tar read)
            loaded_p = calibrated_amplitude(_read_pupil_with_fh(ref, fh=fh)).numpy()
            if loaded_p.shape != self.pupil.shape or not np.allclose(
                loaded_p, self.pupil, rtol=0.0, atol=1e-7
            ):
                raise ValueError(f"The registered pupil differs in {ref}")

            # 2. Parse meta.json at most once per window and reuse across all checks and metadata
            meta = _read_meta_with_fh(ref, fh=fh)

            # 3. Load and validate residual_phase.npy against meta.json
            phase_gt = _read_member_npy(ref, "residual_phase.npy", out_dtype=np.float32, fh=fh)
            if phase_gt.ndim != 3 or len(phase_gt) < 1 or phase_gt.shape[1:] != self.pupil.shape:
                raise ValueError(
                    f"Expected [T, {self.pupil.shape[0]}, {self.pupil.shape[1]}] residual_phase in {ref}"
                )
            n_frames = int(len(phase_gt))
            if meta:
                if "n_frames" in meta and meta["n_frames"] is not None and int(meta["n_frames"]) != n_frames:  # type: ignore[arg-type]
                    raise ValueError(
                        f"meta.json n_frames={meta['n_frames']} disagrees with {n_frames} in {ref}"
                    )
                _validate_phase_metadata(meta, ref)
            if not np.isfinite(phase_gt[:, self.pupil > 0]).all():
                raise ValueError(f"Nonfinite residual_phase over illuminated pupil in {ref}")

            # 4. Field catalog validation and on-axis row discovery
            field_ids = _read_member_npy(ref, "field_ids.npy", fh=fh)
            field_xy = _read_member_npy(ref, "field_xy_arcsec.npy", fh=fh)
            on_axis_idx = _validate_field_catalog(field_ids, field_xy, exp_dir=str(ref))

            # 5. Step-mean float64 PSF stamps [N_fields, 2, S, S]
            psf_j_raw = _read_member_npy(ref, "psf_j.npy", out_dtype=np.float64, fh=fh)
            psf_k_raw = _read_member_npy(ref, "psf_k.npy", out_dtype=np.float64, fh=fh)
            if (
                psf_j_raw.ndim != 3
                or psf_k_raw.shape != psf_j_raw.shape
                or psf_j_raw.shape[0] != len(field_ids)
                or psf_j_raw.shape[1] != psf_j_raw.shape[2]
                or psf_j_raw.shape[1] < 2
            ):
                raise ValueError(f"Invalid psf_j.npy / psf_k.npy shapes in {ref}")

            j_norm = normalize_psf_stamps(
                torch.from_numpy(psf_j_raw),
                n_frames=n_frames,
                flux_atol=self.flux_atol,
            )
            k_norm = normalize_psf_stamps(
                torch.from_numpy(psf_k_raw),
                n_frames=n_frames,
                flux_atol=self.flux_atol,
            )
            true_stamps = torch.stack((j_norm, k_norm), dim=1)  # [N_fields, 2, S, S] float64

            # 6. Wavelength bands, focal pixel scales, run_id, and campaign (reusing meta)
            bands_nm = _resolve_bands_nm_from_ref_and_meta(ref, meta, fh=fh)
            j_mas, k_mas = _resolve_pixel_scales_mas_from_meta(
                ref,
                meta,
                bands_nm,
                pupil_diameter_px=self.pupil_diameter_px,
                fft_size=self.fft_size,
                diameter_m=self.diameter_m,
            )
            run_id = _resolve_run_id_from_ref_and_meta(ref, meta) or ref.name
            campaign = _resolve_campaign_from_ref_and_meta(ref, meta) or "unknown"

            # 6b. Raw underlying DM per-mode sum-of-squares (invariant to command_mode='zero').
            dm_total_sum_sq_nm2 = 0.0
            dm_ho_sum_sq_nm2 = 0.0
            has_raw_dm = False
            if (
                ref.index_file is not None
                and ref.index_sample_idx is not None
                and ref.index_file.is_file()
            ):
                idx_data = _load_index_npz(ref.index_file)
                idx_raw = idx_data["raw"]
                win_dm_sq = idx_raw.get("window_dm_sum_sq")
                win_dm_cnt = idx_raw.get("window_dm_frame_count")
                if (
                    win_dm_sq is not None
                    and win_dm_cnt is not None
                    and int(win_dm_cnt[ref.index_sample_idx]) == n_frames
                ):
                    per_mode_sq = np.asarray(win_dm_sq[ref.index_sample_idx], dtype=np.float64)
                    if per_mode_sq.ndim == 1 and per_mode_sq.size >= 1 and np.isfinite(per_mode_sq).all():
                        dm_total_sum_sq_nm2 = float(np.sum(per_mode_sq, dtype=np.float64))
                        dm_ho_sum_sq_nm2 = (
                            float(np.sum(per_mode_sq[2:], dtype=np.float64))
                            if per_mode_sq.shape[0] > 2
                            else 0.0
                        )
                        has_raw_dm = True

            sample: dict[str, Any] = {
                "exp_idx": exp_idx,
                "exp_dir": str(ref),
                "safe_name": ref.safe_name,
                "run_id": run_id,
                "campaign": campaign,
                "on_axis_idx": on_axis_idx,
                "n_frames": n_frames,
                "bands_nm": bands_nm,
                "j_mas": float(j_mas),
                "k_mas": float(k_mas),
                "phase_gt": torch.from_numpy(phase_gt),
                "field_ids": torch.from_numpy(field_ids),
                "field_xy": torch.from_numpy(field_xy),
                "true_stamps": true_stamps,
                "dm_total_sum_sq_nm2": dm_total_sum_sq_nm2,
                "dm_ho_sum_sq_nm2": dm_ho_sum_sq_nm2,
                "has_raw_dm": has_raw_dm,
            }

            # 7. Optional model inputs: SHWFS frames, single-read time_ticks, DM commands, auxiliary telemetry
            if self.include_model_inputs:
                frames_arr = _read_member_npy(ref, "shwfs_frames.npy", out_dtype=np.float32, fh=fh)
                if frames_arr.ndim != 3 or not len(frames_arr):
                    raise ValueError(f"Expected [T,H,W] detector electrons in {ref}")
                t_len = int(len(frames_arr))
                if t_len != n_frames:
                    raise ValueError(
                        f"shwfs_frames length {t_len} disagrees with residual_phase length {n_frames} in {ref}"
                    )

                step_ns = self.cadence_s * 1e9
                ticks: np.ndarray | None = None
                if _has_member(ref, "time_ticks.npy"):
                    ticks = _read_member_npy(ref, "time_ticks.npy", fh=fh).reshape(-1)
                    if len(ticks) != t_len or (
                        t_len > 1 and not np.allclose(np.diff(ticks), step_ns, rtol=0, atol=0.5)
                    ):
                        raise ValueError(f"Frame times disagree with the configured cadence in {ref}")

                if (
                    "applied_command_delay_steps" in meta
                    and meta["applied_command_delay_steps"] is not None
                    and int(meta["applied_command_delay_steps"]) != self.command_delay_steps  # type: ignore[arg-type]
                ):
                    raise ValueError(
                        f"meta.json applied_command_delay_steps={meta['applied_command_delay_steps']} "
                        f"disagrees with configured command_delay_steps={self.command_delay_steps} in {ref}"
                    )
                if _has_member(ref, "dm_command_time_ticks.npy"):
                    cmd_ticks = _read_member_npy(ref, "dm_command_time_ticks.npy", fh=fh).reshape(-1)
                    if len(cmd_ticks) != t_len or not np.isfinite(cmd_ticks).all():
                        raise ValueError(f"Expected {t_len} finite dm_command_time_ticks in {ref}")
                    if t_len > 1 and not np.allclose(np.diff(cmd_ticks), step_ns, rtol=0, atol=0.5):
                        raise ValueError(f"DM command times disagree with the configured cadence in {ref}")
                    if ticks is None:
                        raise ValueError(
                            f"dm_command_time_ticks.npy requires time_ticks.npy to verify command delay in {ref}"
                        )
                    if len(ticks) != t_len or not np.isfinite(ticks).all():
                        raise ValueError(f"Expected {t_len} finite time_ticks in {ref}")
                    expected_lag = self.command_delay_steps * step_ns
                    if not np.allclose(ticks - cmd_ticks, expected_lag, rtol=0, atol=0.5):
                        raise ValueError(
                            f"dm_command_time_ticks disagrees with expected {self.command_delay_steps}-step "
                            f"({expected_lag:.0f} ns) delay relative to time_ticks in {ref}"
                        )

                commands_raw = _read_member_npy(ref, "dm_commands.npy", fh=fh)
                if commands_raw.shape != (t_len, self.modes):
                    raise ValueError(
                        f"Expected one applied {self.modes}-mode command per detector frame in {ref}"
                    )
                if not np.isfinite(commands_raw).all():
                    raise ValueError(f"Nonfinite dm measurements in {ref}")
                if not has_raw_dm:
                    dm_f64 = np.asarray(commands_raw, dtype=np.float64)
                    sample["dm_total_sum_sq_nm2"] = float(np.sum(dm_f64 * dm_f64, dtype=np.float64))
                    sample["dm_ho_sum_sq_nm2"] = (
                        float(np.sum(dm_f64[:, 2:] * dm_f64[:, 2:], dtype=np.float64))
                        if dm_f64.shape[1] > 2
                        else 0.0
                    )
                    sample["has_raw_dm"] = True
                commands = batch_tensor(commands_raw, "cpu")
                if self.command_mode == "zero":
                    commands = torch.zeros_like(commands)

                telemetry: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                for name in self.telemetry_names:
                    aux = _load_auxiliary_npz(ref, name, fh=fh)
                    if aux is not None:
                        values, times = aux
                        if values.ndim != 2 or min(values.shape) < 1 or times.shape != (len(values),):
                            raise ValueError(
                                f"Expected values [readings, features] and frame_positions [readings] for {name} in {ref}"
                            )
                        if not np.isfinite(times).all():
                            raise ValueError(f"Nonfinite acquisition times for {name} in {ref}")
                        if not np.isfinite(values).all():
                            raise ValueError(f"Nonfinite {name} measurements in {ref}")
                        telemetry[name] = (batch_tensor(values, "cpu"), batch_tensor(times, "cpu"))

                sample["frames"] = torch.from_numpy(frames_arr)[None]
                sample["commands"] = commands
                sample["telemetry"] = telemetry
            elif not has_raw_dm and _has_member(ref, "dm_commands.npy"):
                dm_f64 = _read_member_npy(ref, "dm_commands.npy", out_dtype=np.float64, fh=fh)
                if dm_f64.ndim == 2 and dm_f64.shape[0] == n_frames and dm_f64.shape[1] >= 1 and np.isfinite(dm_f64).all():
                    sample["dm_total_sum_sq_nm2"] = float(np.sum(dm_f64 * dm_f64, dtype=np.float64))
                    sample["dm_ho_sum_sq_nm2"] = (
                        float(np.sum(dm_f64[:, 2:] * dm_f64[:, 2:], dtype=np.float64))
                        if dm_f64.shape[1] > 2
                        else 0.0
                    )
                    sample["has_raw_dm"] = True

        return sample


def build_specula_dataloader(
    dataset: torch.utils.data.Dataset[dict[str, Any]],
    *,
    num_workers: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.utils.data.DataLoader[dict[str, Any]]:
    """Construct a deterministic single-exposure DataLoader with CUDA ``pin_memory`` and spawn-safe workers."""
    dev = torch.device(device)
    workers = resolve_specula_num_workers(num_workers, dev)
    return SpeculaDataLoader(dataset, num_workers=workers, pin_cuda=(dev.type == "cuda"))


__all__ = [
    "ExposureSampleRef",
    "INDEX_FILENAME",
    "SpeculaEvalDataset",
    "SpeculaPretrainDataset",
    "SpeculaSupervisedDataset",
    "TarArraySlice",
    "accumulate_mean_psf_baseline_shard",
    "batch_tensor",
    "build_specula_dataloader",
    "coerce_exposure_ref",
    "exposure_bands_nm",
    "exposure_campaign",
    "exposure_controller_commands",
    "exposure_field_catalog",
    "exposure_frames",
    "exposure_meta",
    "exposure_phase_and_psf_queries",
    "exposure_psf_stamps",
    "exposure_pupil",
    "exposure_readings",
    "exposure_residual_phase",
    "exposure_run_id",
    "exposure_window_sort_key",
    "fold_sample_seed",
    "read_exposures",
    "read_supervised_exposures",
    "resolve_long_psf_exposure_ref",
    "resolve_specula_num_workers",
    "run_psfr_index",
    "sample_training_field_indices",
    "scan_tar_shard",
    "select_stratified_field_indices",
    "streaming_mean_psf_baseline",
    "subsample_validation_records",
    "training_phase_rms",
    "training_scales",
    "validate_command_timestamps",
    "validate_disjoint_exposure_splits",
]
