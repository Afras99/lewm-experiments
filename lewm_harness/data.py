"""Training/validation split, the 25% subset, and step matching.

The split is drawn once, by episode, and saved in the repo (configs/split/pusht_split.json):

  * validation episodes: `val_fraction` of all episodes, held out from training in every run,
    so 100% and 25% runs (and every size and train seed) validate on exactly the same episodes;
  * 25% subset: `fraction`% of the remaining training episodes;
  * the step budget: `reference_epochs` epochs of the 100% training clips, the same for both
    fractions (configs/grid.yaml train.max_steps must equal it).

Upstream le-wm instead splits *clips* 90/10 at random with the train seed, so neighbouring clips
of one episode land on both sides and the validation clips change with the seed and the subset.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

SPLIT_VERSION = 1


def clips_per_episode(lengths, span: int) -> np.ndarray:
    """Clips stable_worldmodel makes from each episode: one per start step with a full span."""
    lengths = np.asarray(lengths, dtype=np.int64)
    return np.where(lengths >= span, lengths - span + 1, 0)


def lengths_digest(lengths) -> str:
    return hashlib.sha256(np.asarray(lengths, dtype=np.int64).tobytes()).hexdigest()[:16]


def episode_subset(n_episodes: int, fraction: int, seed: int) -> np.ndarray:
    """Sorted indices for a `fraction`% by-episode draw from range(n_episodes), fixed by `seed`."""
    if fraction >= 100:
        return np.arange(n_episodes)
    k = round(n_episodes * fraction / 100)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_episodes, size=k, replace=False))


def make_split(lengths, *, span: int, seed: int, val_fraction: float, subset_fraction: int,
               batch_size: int, reference_epochs: int) -> dict:
    """The whole split as a JSON-able dict. Depends only on its arguments."""
    lengths = np.asarray(lengths, dtype=np.int64)
    clips = clips_per_episode(lengths, span)
    usable = np.flatnonzero(clips > 0)                       # episodes too short give no clips
    rng = np.random.default_rng([seed, 0])
    n_val = round(len(usable) * val_fraction)
    val = np.sort(rng.choice(usable, size=n_val, replace=False))
    train_pool = np.setdiff1d(usable, val)                   # sorted
    sub = train_pool[episode_subset(len(train_pool), subset_fraction, seed)]
    n_clips = {"d100": int(clips[train_pool].sum()), f"d{subset_fraction:03d}": int(clips[sub].sum()),
               "val": int(clips[val].sum())}
    spe = {k: v // batch_size for k, v in n_clips.items() if k != "val"}   # drop_last=True
    max_steps = reference_epochs * spe["d100"]
    return {
        "version": SPLIT_VERSION, "seed": seed, "val_fraction": val_fraction,
        "subset_fraction": subset_fraction, "span": span, "batch_size": batch_size,
        "reference_epochs": reference_epochs,
        "n_episodes": int(len(lengths)), "n_episodes_usable": int(len(usable)),
        "lengths_sha256_16": lengths_digest(lengths),
        "n_episodes_by_part": {"d100": int(len(train_pool)), f"d{subset_fraction:03d}": int(len(sub)),
                               "val": int(len(val))},
        "n_train_clips": {k: v for k, v in n_clips.items() if k != "val"},
        "n_val_clips": n_clips["val"],
        "steps_per_epoch": spe,
        "max_steps": max_steps,
        "epochs": {k: round(max_steps / v, 2) for k, v in spe.items()},
        "val_episodes": val.tolist(),
        f"d{subset_fraction:03d}_episodes": sub.tolist(),
        # every usable episode that is not a validation episode trains the 100% runs
    }


def train_episodes(split: dict, fraction: int) -> np.ndarray:
    if fraction >= 100:
        usable = np.arange(split["n_episodes"])
        return np.setdiff1d(usable, split["val_episodes"])   # too-short episodes give no clips anyway
    key = f"d{fraction:03d}_episodes"
    if key not in split:
        raise KeyError(f"The split file has no {fraction}% subset ({key}).")
    return np.asarray(split[key])


def clip_indices_for(dataset_clip_indices, episodes) -> list[int]:
    """Positions in dataset.clip_indices whose episode is in `episodes`."""
    keep = set(int(e) for e in episodes)
    return [i for i, c in enumerate(dataset_clip_indices) if int(c[0]) in keep]


def save_split(split: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # one line per list so the file diffs well and stays readable
    lines = ["{"]
    items = list(split.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        lines.append(f"  {json.dumps(k)}: {json.dumps(v)}{comma}")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n")


def load_split(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def check_split(split: dict, lengths, *, span: int, seed: int, val_fraction: float,
                subset_fraction: int, batch_size: int, reference_epochs: int) -> None:
    """Raise if the saved split does not match this dataset and these settings."""
    fresh = make_split(lengths, span=span, seed=seed, val_fraction=val_fraction,
                       subset_fraction=subset_fraction, batch_size=batch_size,
                       reference_epochs=reference_epochs)
    diff = [k for k in fresh if fresh[k] != split.get(k)]
    if diff:
        raise RuntimeError(f"Saved split does not match this dataset/settings (differs in {diff}). "
                           "Do not regenerate it mid-study; check the dataset file first.")

