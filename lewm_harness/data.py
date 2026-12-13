"""Training-data subsets and step matching."""
from __future__ import annotations

import math

import numpy as np


def episode_subset(n_episodes: int, fraction: int, seed: int) -> np.ndarray:
    """Sorted episode indices for a `fraction`% subset, drawn by episode with a fixed seed.

    The draw depends only on (n_episodes, fraction, seed), so every size and train seed
    sees the same subset.
    """
    if fraction >= 100:
        return np.arange(n_episodes)
    k = round(n_episodes * fraction / 100)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_episodes, size=k, replace=False))


def restrict_to_episodes(dataset, episodes: np.ndarray) -> int:
    """Keep only the training clips whose episode is in `episodes`. Returns the clip count.

    stable_worldmodel datasets index clips through ``dataset.clip_indices``, a list of
    (episode_idx, start_step) pairs, so filtering that list is enough.
    """
    keep = set(int(e) for e in episodes)
    dataset.clip_indices = [c for c in dataset.clip_indices if int(c[0]) in keep]
    return len(dataset.clip_indices)


def steps_per_epoch(n_clips: int, train_split: float, batch_size: int) -> int:
    """Optimizer steps in one epoch, matching train.py (random_split then drop_last=True)."""
    n_train = int(math.floor(n_clips * train_split))
    return n_train // batch_size


def step_budget(n_clips_full: int, n_clips_run: int, train_split: float, batch_size: int,
                reference_epochs: int) -> tuple[int, int]:
    """(max_steps, max_epochs) so every run gets the steps of `reference_epochs` on the full data."""
    max_steps = reference_epochs * steps_per_epoch(n_clips_full, train_split, batch_size)
    per_epoch = steps_per_epoch(n_clips_run, train_split, batch_size)
    return max_steps, math.ceil(max_steps / per_epoch)
