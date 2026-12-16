from lewm_harness import timing


def test_gpu_key():
    assert timing.gpu_key("Tesla T4") == "T4"
    assert timing.gpu_key("NVIDIA L4") == "L4"
    assert timing.gpu_key("NVIDIA A100-SXM4-40GB") == "A100"
    assert timing.gpu_key("NVIDIA A100-SXM4-80GB") == "A100-80GB"


def test_projection_counts_x2_control():
    rows = [{"size": "s1", "sec_per_step": 2.0, "gpu": "Tesla T4"},
            {"size": "s1", "sec_per_step": 2.0, "gpu": "Tesla T4"},
            {"size": "s2", "sec_per_step": 1.0, "gpu": "Tesla T4"}]
    p = timing.project(rows, 3600, ["s1", "s2", "s3"], [100, 25], [0, 1, 2])
    assert p["runs_per_size"] == {"s1": 8, "s2": 6}          # s1 gets the 2x-steps control
    assert p["hours_per_full_run"] == {"s1": 2.0, "s2": 1.0}
    assert p["grid_hours_total"] == 16 + 6
    assert p["colab_units_total"] == round(22 * 1.19)


def test_projection_costs_each_fraction_and_control_at_100():
    rows = [{"size": "s1", "fraction": 100, "sec_per_step": 3.0, "gpu": "NVIDIA L4"},
            {"size": "s1", "fraction": 25, "sec_per_step": 1.0, "gpu": "NVIDIA L4"}]
    p = timing.project(rows, 3600, ["s1"], [100, 25], [0, 1, 2])
    # 3 seeds x (3 h + 1 h) + control 2 x 3 h = 18 h (the old mean-based count gave 16 h)
    assert p["grid_hours_by_size"] == {"s1": 18.0}


def test_write_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "TIMING_DIR", tmp_path)
    m = {"gpu": "Tesla T4", "gpu_vram_gb": 15, "cpus": 2, "ram_gb": 12.7, "local_disk_gb": 112}
    rows = [{"run_id": "s1_d100_t0__timing", "size": "s1", "fraction": 100, "sec_per_step": 2.1,
             "data_wait_sec_per_step": 1.9, "compute_sec_per_step": 0.2, "data_wait_share": 0.9,
             "projected_full_run_hours": 80.0, "gpu": "Tesla T4"}]
    p = timing.project(rows, 137000, ["s1"], [100, 25], [0, 1, 2])
    out = timing.write(m, rows, p, "free1")
    assert out.exists() and (tmp_path / "timing.csv").read_text().count("\n") == 2
    assert "90%" in timing.report(m, rows, p)
