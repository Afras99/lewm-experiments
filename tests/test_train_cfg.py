"""Training config built from le-wm's own config + the grid (no GPU or data needed)."""
from lewm_harness.runs import Run
from lewm_harness.train import build_cfg, loader_workers


def test_loader_workers_fit_the_machine():
    # upstream uses 6 workers x prefetch 3 (~5 GB of decoded frames in flight): too much for 2-CPU,
    # 12 GB Colab runtimes, where the first S1 smoke run was OOM-killed
    assert loader_workers("auto", cpus=2) == 2
    assert loader_workers("auto", cpus=12) == 6
    assert loader_workers(4, cpus=2) == 4


def test_build_cfg_uses_grid_settings():
    cfg = build_cfg(Run("s1", 25, 0))
    assert cfg.loader.batch_size == 128
    assert cfg.loader.prefetch_factor == 2
    assert 1 <= cfg.loader.num_workers <= 6
    assert cfg.model.encoder.intermediate_size == 384   # S1 gotcha


def test_user_override_wins():
    cfg = build_cfg(Run("s1", 25, 0), ["num_workers=1"])
    assert cfg.loader.num_workers == 1
