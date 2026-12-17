"""One-time, lossless copy of the training dataset with one image per HDF5 chunk.

Why: `pusht_expert_train.h5` stores `pixels` (224x224x3 uint8) in Blosc-compressed chunks of
100 frames (15 MB each). A training clip uses 4 frames, but HDF5 can only decompress whole
chunks, so every clip decompresses 100-200 frames it does not use, and with shuffled clips the
chunk cache almost never helps. That decompression is the "data wait" in results/timing.

`rechunk()` writes `pusht_expert_train.frames.h5` next to it: every column copied unchanged,
`pixels` with the same Blosc settings but chunks of one frame. The values are bit-for-bit the
same (checked here on a sample of frames, and by train.py against the original file before
every run), so training sees exactly the same data; it only decompresses the 4 frames it uses.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

BLOSC_FILTER = 32001
_BLOSC_CNAMES = {0: "blosclz", 1: "lz4", 2: "lz4hc", 3: "snappy", 4: "zlib", 5: "zstd"}


def frames_path(src: Path) -> Path:
    return src.with_name(src.name[: -len(".h5")] + ".frames.h5")


def _pixel_compression(d):
    """h5py create_dataset kwargs reproducing the source dataset's compression, per frame."""
    import hdf5plugin

    plist = d.id.get_create_plist()
    filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
    if not filters:
        return {}
    if len(filters) != 1 or filters[0][0] != BLOSC_FILTER:
        raise RuntimeError(f"Unexpected filters on pixels: {filters}; not rechunking.")
    vals = list(filters[0][2])
    # Blosc cd_values: [version, version, typesize, chunk bytes, clevel, shuffle, compressor]
    clevel = vals[4] if len(vals) > 4 else 5
    shuffle = vals[5] if len(vals) > 5 else 1
    cname = _BLOSC_CNAMES.get(vals[6] if len(vals) > 6 else 0, "blosclz")
    return dict(hdf5plugin.Blosc(cname=cname, clevel=int(clevel), shuffle=int(shuffle)))


def rechunk(src: Path, dst: Path | None = None, block: int = 2000, n_verify: int = 3000,
            seed: int = 0) -> Path:
    import h5py
    import hdf5plugin  # noqa: F401  registers the Blosc filter

    src = Path(src)
    dst = Path(dst) if dst else frames_path(src)
    if dst.exists():
        print(f"{dst} already exists; verifying it.", flush=True)
        verify(src, dst, n_verify, seed)
        return dst
    tmp = dst.with_name(dst.name + ".partial")
    t0 = time.time()
    with h5py.File(src, "r") as fi, h5py.File(tmp, "w") as fo:
        for k, v in fi.attrs.items():
            fo.attrs[k] = v
        for k in fi.keys():
            d = fi[k]
            if k != "pixels":
                fi.copy(d, fo, name=k)
                continue
            n = d.shape[0]
            out = fo.create_dataset(k, shape=d.shape, dtype=d.dtype, chunks=(1, *d.shape[1:]),
                                    **_pixel_compression(d))
            for a, v in d.attrs.items():
                out.attrs[a] = v
            for s in range(0, n, block):
                e = min(s + block, n)
                out[s:e] = d[s:e]
                if (s // block) % 50 == 0:
                    rate = e / max(time.time() - t0, 1e-9)
                    print(f"  pixels {e:,}/{n:,} frames, {(n - e) / rate / 60:.0f} min left", flush=True)
    os.replace(tmp, dst)
    print(f"Wrote {dst} ({dst.stat().st_size / 2**30:.1f} GB) in {(time.time() - t0) / 60:.1f} min", flush=True)
    verify(src, dst, n_verify, seed)
    return dst


def verify(src: Path, dst: Path, n: int = 3000, seed: int = 0) -> None:
    """Raise unless every column matches: small columns fully, pixels on `n` random frames
    plus the first and last frame."""
    import h5py
    import hdf5plugin  # noqa: F401

    rng = np.random.default_rng(seed)
    with h5py.File(src, "r") as fi, h5py.File(dst, "r") as fo:
        if set(fi.keys()) != set(fo.keys()):
            raise RuntimeError(f"Columns differ: {sorted(fi.keys())} vs {sorted(fo.keys())}")
        for k in fi.keys():
            a, b = fi[k], fo[k]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise RuntimeError(f"{k}: shape/dtype differ")
            if k != "pixels":
                if not np.array_equal(a[...], b[...]):
                    raise RuntimeError(f"{k}: values differ")
                continue
            idx = np.unique(np.concatenate([[0, a.shape[0] - 1], rng.integers(0, a.shape[0], n)]))
            for i in idx:
                if not np.array_equal(a[int(i)], b[int(i)]):
                    raise RuntimeError(f"pixels frame {int(i)} differs")
    print(f"Verified {dst.name}: all small columns identical, {len(idx)} pixel frames identical.", flush=True)
