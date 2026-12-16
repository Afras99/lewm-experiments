"""Training config built from le-wm's own config + the grid (no GPU or data needed)."""
import re
from lewm_harness.runs import Run
from lewm_harness.train import build_cfg, loader_prefetch, loader_workers


def test_loader_workers_fit_the_machine():
    # upstream uses 6 workers x prefetch 3 (~5 GB of decoded frames in flight): too much for 2-CPU,
    # 12 GB Colab runtimes, where the first S1 smoke run was OOM-killed
    assert loader_workers("auto", cpus=2) == 2
    assert loader_workers("auto", cpus=12) == 6
    assert loader_workers(4, cpus=2) == 4
    assert loader_prefetch("auto", ram_gb=53) == 3      # upstream value on Colab Pro
    assert loader_prefetch("auto", ram_gb=12.7) == 2
    assert loader_prefetch(2, ram_gb=53) == 2


def test_build_cfg_uses_grid_settings():
    cfg = build_cfg(Run("s1", 25, 0))
    assert cfg.loader.batch_size == 128
    assert cfg.loader.prefetch_factor in (2, 3)
    assert 1 <= cfg.loader.num_workers <= 6
    assert cfg.model.encoder.intermediate_size == 384   # S1 gotcha


def test_user_override_wins():
    cfg = build_cfg(Run("s1", 25, 0), ["num_workers=1"])
    assert cfg.loader.num_workers == 1


def test_set_grid_max_steps(tmp_path, monkeypatch):
    import shutil
    import pytest
    from lewm_harness import runs, train
    shutil.copytree(runs.CONFIGS, tmp_path / "configs")
    monkeypatch.setattr(runs, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(train, "CONFIGS", tmp_path / "configs")
    g = tmp_path / "configs" / "grid.yaml"     # the live config already has max_steps set
    g.write_text(re.sub(r"(?m)^(  max_steps: )\S+", r"\g<1>null", g.read_text(), count=1))
    assert runs.grid()["train"]["max_steps"] is None
    train.set_grid_max_steps(123456)
    assert runs.grid()["train"]["max_steps"] == 123456
    assert "# set by `lewm.py split`" in (tmp_path / "configs" / "grid.yaml").read_text()   # comments kept
    train.set_grid_max_steps(123456)                       # same number again is fine
    with pytest.raises(RuntimeError):
        train.set_grid_max_steps(99)                       # never silently changed
