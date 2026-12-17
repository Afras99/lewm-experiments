"""Faster training data reads, with byte-identical samples.

stable_worldmodel 0.1.1's HDF5Dataset._load_slice reads every frame of a clip's span
(num_steps x frameskip = 4 x 5 = 20 frames on Push-T) and then keeps every 5th one
(`data[start:end][::frameskip]`). Only 4 of the 20 pixel frames reach the model, so 80% of
the image bytes read from disk (and decompressed) are thrown away. That read is most of the
"data wait" in results/timing.

`patch_strided_reads()` replaces that one line: it reads only the frames that are kept, one
frame each (`np.stack([data[i] for i in range(start, end, frameskip)])`): the same 4 frames,
in the same order, with the same values. (h5py's own strided slice `data[start:end:5]` is
correct but ~15x slower than reading the full span, so it is not used.) Nothing else changes: same clips, same shuffle, same batch size,
same transforms, same model, same optimizer. Actions are still read in full (as upstream),
and cached columns are untouched.

`check_identical()` compares patched and original samples on real clips and raises if any
tensor differs; train.py runs it before every training run, so the patch can never change
what the model sees without stopping the run.
"""
from __future__ import annotations

import numpy as np

_PATCHED_ATTR = "_lewm_strided_reads"


def _strided_load_slice(self, ep_idx: int, start: int, end: int) -> dict:
    # Copy of stable_worldmodel 0.1.1 HDF5Dataset._load_slice; the only change is marked.
    import torch

    self._open()
    g_start, g_end = (
        self.offsets[ep_idx] + start,
        self.offsets[ep_idx] + end,
    )
    steps = {}
    for col in self._keys:
        src = self._cache if col in self._cache else self.h5_file
        if col == "action":
            data = src[col][g_start:g_end]
        elif col in self._cache:     # in-memory numpy array: same strided view as upstream
            data = src[col][g_start:g_end][:: self.frameskip]
        else:                        # CHANGED: upstream reads src[col][g_start:g_end] and keeps [::frameskip]
            ds = src[col]
            data = np.stack([ds[i] for i in range(g_start, g_end, self.frameskip)])

        if data.dtype == np.object_ or data.dtype.kind in ("S", "U"):
            val = data[0] if len(data) > 0 else b""
            steps[col] = val.decode() if isinstance(val, bytes) else val
        else:
            steps[col] = torch.from_numpy(data)
            if data.ndim == 4 and data.shape[-1] in (1, 3):
                steps[col] = steps[col].permute(0, 3, 1, 2)

    return self.transform(steps) if self.transform else steps


def patch_strided_reads() -> bool:
    """Install the strided read on HDF5Dataset. Returns True if it is (now) installed."""
    from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

    if getattr(HDF5Dataset, _PATCHED_ATTR, False):
        return True
    HDF5Dataset._lewm_original_load_slice = HDF5Dataset._load_slice
    HDF5Dataset._load_slice = _strided_load_slice
    setattr(HDF5Dataset, _PATCHED_ATTR, True)
    return True


def _equal(a, b) -> bool:
    import torch

    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


def check_identical(dataset, n: int = 16, seed: int = 0, reference=None) -> int:
    """Raise if patched and original reads differ on `n` clips (raw and transformed). Returns n.

    `reference`: the original dataset file opened the same way (e.g. when `dataset` is the
    one-frame-per-chunk copy from lewm_harness/rechunk.py); its clips are read with upstream's
    own reader and must equal this dataset's clips exactly."""
    from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

    if not isinstance(dataset, HDF5Dataset) or not getattr(HDF5Dataset, _PATCHED_ATTR, False):
        return 0
    if reference is not None and list(reference.clip_indices) != list(dataset.clip_indices):
        raise RuntimeError("The dataset copy and the original have different clips.")
    orig = HDF5Dataset._lewm_original_load_slice
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    for i in idx:
        ep, start = dataset.clip_indices[int(i)]
        end = start + dataset.span
        new = _strided_load_slice(dataset, ep, start, end)
        old = orig(reference if reference is not None else dataset, ep, start, end)
        if not _equal(new, old):
            raise RuntimeError(f"Strided read differs from the original on clip {int(i)} "
                               f"(episode {ep}, start {start}). Set train.strided_reads: false.")
    return len(idx)
