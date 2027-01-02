import numpy as np
import pandas as pd
import pytest

from lewm_harness import neargoal as ng

STATE = np.array([100.0, 100.0, 300.0, 300.0, 0.7, 5.0, 5.0])


@pytest.fixture(scope="module")
def scene():
    return ng.Scene()


def fake_shifts(n=6):
    rows = [(g, f, d, k) for g in range(n) for f, d, k in [("goal", 0.0, -1)] + ng.conditions()]
    return pd.DataFrame(rows, columns=["goal", "factor", "shift", "direction"])


def test_sizes_hold_every_level_and_its_half():
    assert all(float(d) in ng.SIZES and d / 2 in ng.SIZES for d in ng.LEVELS)


def test_shift_moves_one_thing_by_the_right_amount():
    for f, d, k in ng.conditions():
        s = ng.shifted(STATE, f, d, k)
        pusher, block = np.linalg.norm(s[:2] - STATE[:2]), np.linalg.norm(s[2:4] - STATE[2:4])
        ang = np.rad2deg(abs(s[4] - STATE[4]))
        want = {"pusher_pos": (d, 0, 0), "block_pos": (0, d, 0), "block_ang": (0, 0, d)}[f]
        np.testing.assert_allclose((pusher, block, ang), want, atol=1e-9)


def test_scene_places_exactly_without_physics(scene):
    for s in (STATE, ng.shifted(STATE, "block_ang", 15, 1), ng.shifted(STATE, "block_pos", 8, 3)):
        scene.place(s)
        o = scene.env._get_obs()
        np.testing.assert_allclose(o[:5], s[:5], atol=1e-9)
    a = scene.image()
    scene.place(ng.shifted(STATE, "pusher_pos", 40, 0))
    b = scene.image()
    scene.place(s)
    assert (scene.image() == a).all() and (a != b).any()


def test_overlap_and_walls(scene):
    scene.place(STATE)
    assert scene.valid() and scene.penetration() < 0
    on_block = STATE.copy(); on_block[:2] = on_block[2:4]
    scene.place(on_block)
    assert scene.penetration() > ng.OVERLAP_TOL and not scene.valid()
    out = STATE.copy(); out[:2] = (10, 100)
    scene.place(out)
    assert not scene.inside_walls()


def test_goals_are_validation_episodes_and_fixed():
    lengths, val = np.full(50, 60), list(range(0, 50, 2))
    a = ng.pick_goals(lengths, np.arange(50) * 60, val, n=20)
    assert a.equals(ng.pick_goals(lengths, np.arange(50) * 60, val, n=20))
    assert set(a["episode"]) <= set(val) and a["episode"].is_unique
    assert a["step"].between(25, 59).all() and (a["row"] == a["episode"] * 60 + a["step"]).all()


def test_perfect_blind_and_tied_costs():
    sh = fake_shifts()
    good = ng.correct_share(sh, sh["shift"].to_numpy() ** 2)
    assert (good[["all", "same"]] == 1).all().all()
    assert set(good.query("factor == 'block_pos'")["pairs"]) == {64}
    tied = ng.correct_share(sh, np.zeros(len(sh)))
    assert (tied[["all", "same"]] == 0).all().all()
    half = ng.correct_share(sh, np.random.default_rng(0).random(len(sh)))
    assert abs(half["all"].mean() - 0.5) < 0.05


def test_cost_uses_its_own_goal():
    sh = fake_shifts(3)
    emb = np.repeat(sh["goal"].to_numpy()[:, None] * 10.0, 4, 1)
    emb[:, 0] += sh["shift"]
    np.testing.assert_allclose(ng.costs(sh, emb), sh["shift"] ** 2)


def test_limit_and_growth_rule():
    sh = fake_shifts(40)
    rng = np.random.default_rng(1)
    s4 = ng.correct_share(sh, sh["shift"].to_numpy())
    noisy = sh["shift"] + np.where(sh["factor"] == "pusher_pos", rng.normal(0, 4, len(sh)), 0)
    s2 = ng.correct_share(sh, noisy.to_numpy())
    t = ng.summarise({"s4": {0: s4}, "s2": {0: s2}}, n_goals=40, n_boot=300)
    assert t.query("size == 's4'")["limit"].eq(2).all()
    assert ng.grows(t, "pusher_pos") is True
    assert ng.grows(t, "block_pos") is False and ng.grows(t, "block_ang") is False
    blind = ng.correct_share(sh, np.zeros(len(sh)))
    t = ng.summarise({"s4": {0: blind}, "s2": {0: s2}}, n_goals=40, n_boot=50)
    assert ng.grows(t, "block_pos") is None


def test_missing_shifts_are_skipped():
    sh = fake_shifts(5)
    sh = sh[~((sh["goal"] == 0) & (sh["factor"] == "block_pos") & (sh["shift"] >= 20))].reset_index(drop=True)
    share = ng.correct_share(sh, sh["shift"].to_numpy())
    t = ng.summarise({"s4": {0: share}}, n_goals=5, n_boot=50).query("factor == 'block_pos'").set_index("d")
    assert t.loc[40, "goals"] == 4 and t.loc[2, "goals"] == 5 and t["correct"].eq(1).all()
