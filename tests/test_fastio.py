"""Strided pixel reads (lewm_harness/fastio.py) give exactly upstream's samples (CPU, no dataset)."""
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")


def _fake_h5(path, rng):
    lens = rng.integers(15, 80, size=30)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    T = int(lens.sum())
    with h5py.File(path, "w") as f:
        f.create_dataset("pixels", data=rng.integers(0, 255, (T, 32, 32, 3), dtype=np.uint8),
                         chunks=(1, 32, 32, 3), compression="gzip")
        for k, d in (("action", 2), ("proprio", 4), ("state", 7)):
            f.create_dataset(k, data=rng.normal(size=(T, d)).astype(np.float32), chunks=(1, d))
        f["ep_len"] = lens.astype(np.int32)
        f["ep_offset"] = offs.astype(np.int64)


def test_strided_reads_identical(tmp_path):
    from stable_worldmodel.data.formats.hdf5 import HDF5Dataset
    from lewm_harness import fastio
    p = tmp_path / "fake.h5"
    _fake_h5(p, np.random.default_rng(0))
    kw = dict(path=p, frameskip=5, num_steps=4, keys_to_load=["pixels", "action", "proprio", "state"],
              keys_to_cache=["action", "proprio", "state"])
    ds = HDF5Dataset(**kw)
    orig, good = HDF5Dataset._load_slice, fastio._strided_load_slice
    old = [ds[i] for i in range(len(ds))]
    try:
        fastio.patch_strided_reads()
        new = [ds[i] for i in range(len(ds))]
        assert all(fastio._equal(a, b) for a, b in zip(old, new))
        assert new[0]["pixels"].shape == (4, 3, 32, 32) and new[0]["action"].shape == (4, 10)
        assert fastio.check_identical(ds, n=20) == 20
        fastio._strided_load_slice = lambda self, e, s, en: {**good(self, e, s, en), "pixels": good(self, e, s, en)["pixels"] + 1}
        with pytest.raises(RuntimeError):
            fastio.check_identical(ds, n=3)
    finally:
        fastio._strided_load_slice = good
        HDF5Dataset._load_slice = orig
        if hasattr(HDF5Dataset, fastio._PATCHED_ATTR):
            delattr(HDF5Dataset, fastio._PATCHED_ATTR)


def test_rechunked_copy_matches_original(tmp_path):
    hdf5plugin = pytest.importorskip("hdf5plugin")
    from stable_worldmodel.data.formats.hdf5 import HDF5Dataset
    from lewm_harness import fastio, rechunk
    rng = np.random.default_rng(1)
    lens = rng.integers(25, 60, size=12)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    T = int(lens.sum())
    src = tmp_path / "train.h5"
    with h5py.File(src, "w") as f:   # like pusht_expert_train.h5: 100-frame Blosc chunks
        f.create_dataset("pixels", data=rng.integers(0, 255, (T, 32, 32, 3), dtype=np.uint8),
                         chunks=(100, 32, 32, 3), **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=1))
        f.create_dataset("action", data=rng.normal(size=(T, 2)).astype(np.float32))
        f["ep_len"] = lens.astype(np.int32)
        f["ep_offset"] = offs.astype(np.int64)
    dst = rechunk.rechunk(src, block=97, n_verify=50)
    with h5py.File(dst) as f:
        assert f["pixels"].chunks == (1, 32, 32, 3)
    kw = dict(frameskip=5, num_steps=4, keys_to_load=["pixels", "action"], keys_to_cache=["action"])
    orig, good = HDF5Dataset._load_slice, fastio._strided_load_slice
    try:
        fastio.patch_strided_reads()
        ref, new = HDF5Dataset(path=src, **kw), HDF5Dataset(path=dst, **kw)
        assert fastio.check_identical(new, n=30, reference=ref) == 30
        new.h5_file.close()
        new.h5_file = None
        with h5py.File(dst, "a") as f:
            f["pixels"][:] = f["pixels"][:] ^ 1          # a wrong copy must be caught
        new = HDF5Dataset(path=dst, **kw)
        with pytest.raises(RuntimeError):
            fastio.check_identical(new, n=30, reference=ref)
        with pytest.raises(RuntimeError):
            rechunk.verify(src, dst)
    finally:
        fastio._strided_load_slice = good
        HDF5Dataset._load_slice = orig
        if hasattr(HDF5Dataset, fastio._PATCHED_ATTR):
            delattr(HDF5Dataset, fastio._PATCHED_ATTR)
