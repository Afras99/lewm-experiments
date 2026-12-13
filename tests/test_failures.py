import numpy as np
from lewm_harness.failures import episode_table

G = np.array([[200, 200, 300, 300, 1.0, 0, 0]], float)


def traj(start, end, T=51):
    w = np.linspace(0, 1, T)[None, :, None]
    return start[:, None, :] * (1 - w) + end[:, None, :] * w


def row(start, end):
    return episode_table(traj(np.array([start], float), np.array([end], float)), G).iloc[0]


def test_success():
    r = row([100, 100, 250, 250, 0.5, 0, 0], [201, 201, 301, 301, 1.02, 0, 0])
    assert r.success and r.failure_type == "success"


def test_pusher_only():
    r = row([100, 100, 250, 250, 0.5, 0, 0], [150, 150, 302, 302, 1.0, 0, 0])
    assert not r.success and r.block_only_success and r.failure_type == "pusher_only"


def test_wrong_angle():
    r = row([100, 100, 250, 250, 1.0 + np.deg2rad(60), 0, 0], [200, 200, 300, 300, 1.0 + np.deg2rad(30), 0, 0])
    assert r.failure_type == "wrong_angle"


def test_pushed_away():
    r = row([200, 200, 280, 280, 1.0, 0, 0], [100, 100, 100, 100, 1.0, 0, 0])
    assert r.failure_type == "pushed_away"


def test_barely_moves():
    r = row([100, 100, 200, 200, 1.0, 0, 0], [300, 300, 202, 202, 1.0, 0, 0])
    assert r.failure_type == "barely_moves"


def test_angle_wraps():
    r = row([100, 100, 250, 250, 0.5, 0, 0], [200, 200, 300, 300, 2 * np.pi - 0.05, 0, 0])
    G2 = G.copy(); G2[0, 4] = 0.05
    t = episode_table(traj(np.array([[100, 100, 250, 250, 0.5, 0, 0]], float),
                           np.array([[200, 200, 300, 300, 2 * np.pi - 0.05, 0, 0]], float)), G2).iloc[0]
    assert t.success
