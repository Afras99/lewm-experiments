import json

import numpy as np
import pytest

from lewm_harness import data as hd


def lengths(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = rng.integers(60, 300, size=n)
    out[:5] = 10          # a few episodes too short for one clip (span 20)
    return out


KW = dict(span=20, seed=2026, val_fraction=0.1, subset_fraction=25, batch_size=128, reference_epochs=10)


def test_subset_is_fixed_and_by_episode():
    a, b = hd.episode_subset(20000, 25, 2026), hd.episode_subset(20000, 25, 2026)
    assert len(a) == 5000 and np.array_equal(a, b) and len(np.unique(a)) == 5000
    assert len(hd.episode_subset(20000, 100, 2026)) == 20000


def test_clips_match_stable_worldmodel():
    # stable_worldmodel: one clip per start in range(length - span + 1), none if length < span
    L = np.array([10, 20, 21, 100])
    assert hd.clips_per_episode(L, 20).tolist() == [0, 1, 2, 81]


def test_split_val_shared_and_disjoint():
    L = lengths()
    sp = hd.make_split(L, **KW)
    assert sp == hd.make_split(L, **KW)                               # deterministic
    val, sub = set(sp["val_episodes"]), set(sp["d025_episodes"])
    full = set(hd.train_episodes(sp, 100).tolist())
    assert not val & full and not val & sub and sub <= full           # val never trains, subset in train pool
    assert not set(range(5)) & val                                    # too-short episodes never validate
    assert len(val) == round(1995 * 0.1)
    assert len(sub) == round(len(set(range(5, 2000)) - val) * 0.25)


def test_step_count_same_for_both_fractions():
    L = lengths()
    sp = hd.make_split(L, **KW)
    clips = hd.clips_per_episode(L, 20)
    train = [e for e in range(len(L)) if e not in set(sp["val_episodes"])]
    assert sp["max_steps"] == 10 * (int(clips[train].sum()) // 128)
    assert sp["steps_per_epoch"]["d025"] == int(clips[sp["d025_episodes"]].sum()) // 128
    assert 35 < sp["epochs"]["d025"] < 45 and sp["epochs"]["d100"] == 10


def test_clip_indices_and_check(tmp_path):
    L = lengths(200)
    sp = hd.make_split(L, **KW)
    clip_idx = [(ep, s) for ep, n in enumerate(L) if n >= 20 for s in range(n - 20 + 1)]
    val = hd.clip_indices_for(clip_idx, sp["val_episodes"])
    tr = hd.clip_indices_for(clip_idx, hd.train_episodes(sp, 100))
    assert len(val) == sp["n_val_clips"] and len(tr) == sp["n_train_clips"]["d100"]
    assert not set(val) & set(tr) and len(val) + len(tr) == len(clip_idx)
    p = tmp_path / "split.json"
    hd.save_split(sp, p)
    assert hd.load_split(p) == json.loads(json.dumps(sp))
    hd.check_split(hd.load_split(p), L, **KW)
    L2 = L.copy(); L2[50] += 1
    with pytest.raises(RuntimeError):
        hd.check_split(hd.load_split(p), L2, **KW)
