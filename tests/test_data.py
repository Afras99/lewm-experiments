import numpy as np
from lewm_harness.data import episode_subset, step_budget


def test_subset_is_fixed_and_by_episode():
    a, b = episode_subset(20000, 25, 2026), episode_subset(20000, 25, 2026)
    assert len(a) == 5000 and np.array_equal(a, b) and len(np.unique(a)) == 5000
    assert len(episode_subset(20000, 100, 2026)) == 20000


def test_step_budget_matches_full_data():
    steps, epochs = step_budget(1_000_000, 250_000, 0.9, 128, 10)
    assert steps == 10 * (900_000 // 128)
    assert epochs == 41  # ~40 epochs of the 25% subset, rounded up
