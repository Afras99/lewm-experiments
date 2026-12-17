"""Success tests and state-based failure types for Push-T.

State layout (stable_worldmodel PushT._get_obs): [pusher x, pusher y, block x, block y,
block angle, pusher vx, pusher vy], in environment units (arena 512 x 512).

Official success (PushT.eval_state), checked at every step, success if any step passes:
    || [pusher xy, block xy] - goal ||  < 20   and   block angle error < 20 deg
Note the 20 units is ONE distance over the stacked 4-vector, not 20 for each body.

Block-only success: || block xy - goal block xy || < 20 and angle error < 20 deg (pusher ignored).

Failure types (first rule that matches wins). The thresholds in RULES are a DRAFT: freeze
them on the released checkpoint's three seeds and check them against the hand labels for
seed 42 (notebooks/LeWorldModel_PushT_Colab.ipynb) before evaluating any new model. After that, do not change them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POS_TOL = 20.0
ANG_TOL = np.deg2rad(20.0)

RULES = {
    "near_pos": 40.0,          # near_miss: final official distance below this ...
    "near_ang_deg": 40.0,      # ... and final angle error below this
    "pushed_away_ratio": 1.1,  # pushed_away: final block error > ratio x initial block error
    "barely_moves_pos": 10.0,  # barely_moves: block net and path movement below this (units) ...
    "barely_moves_ang_deg": 5.0,  # ... and total block rotation below this
    "stall_window": 20,        # stall: no improvement in the official distance over the last N steps ...
    "stall_gain": 0.3,         # ... after having closed at least this share of the initial distance
}

FAILURE_TYPES = ["pusher_only", "wrong_angle", "near_miss", "pushed_away", "barely_moves", "stall", "far"]


def angle_error(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def errors(states: np.ndarray, goal: np.ndarray) -> dict:
    """Per-step errors. states (N, T, 7), goal (N, 7) -> dict of (N, T) arrays."""
    g = goal[:, None, :]
    return {
        "official_pos": np.linalg.norm(states[..., :4] - g[..., :4], axis=-1),
        "pusher_pos": np.linalg.norm(states[..., :2] - g[..., :2], axis=-1),
        "block_pos": np.linalg.norm(states[..., 2:4] - g[..., 2:4], axis=-1),
        "block_ang": angle_error(states[..., 4], g[..., 4]),
    }


def classify(e: dict, i: int, official_ok: bool, rules: dict = RULES) -> str:
    if official_ok:
        return "success"
    op, bp, ba = e["official_pos"][i], e["block_pos"][i], e["block_ang"][i]
    if bp[-1] < POS_TOL and ba[-1] < ANG_TOL:
        return "pusher_only"
    if bp[-1] < POS_TOL:
        return "wrong_angle"
    if op[-1] < rules["near_pos"] and ba[-1] < np.deg2rad(rules["near_ang_deg"]):
        return "near_miss"
    if bp[-1] > rules["pushed_away_ratio"] * max(bp[0], 1e-6):
        return "pushed_away"
    return ""  # resolved in episode_table, where the trajectory of the block is available


def episode_table(states: np.ndarray, goal: np.ndarray, rules: dict = RULES) -> pd.DataFrame:
    """One row per episode: success flags, final/best errors and the failure type."""
    e = errors(states, goal)
    step_ok = (e["official_pos"] < POS_TOL) & (e["block_ang"] < ANG_TOL)
    block_ok = (e["block_pos"] < POS_TOL) & (e["block_ang"] < ANG_TOL)
    step_ok, block_ok = step_ok[:, 1:], block_ok[:, 1:]  # index 0 is the state before acting
    success = step_ok.any(1)

    block_xy, block_a = states[..., 2:4], np.unwrap(states[..., 4], axis=1)
    net_move = np.linalg.norm(block_xy[:, -1] - block_xy[:, 0], axis=-1)
    path_move = np.linalg.norm(np.diff(block_xy, axis=1), axis=-1).sum(1)
    rotation = np.abs(np.diff(block_a, axis=1)).sum(1)

    types = []
    w = rules["stall_window"]
    for i in range(len(states)):
        t = classify(e, i, bool(success[i]), rules)
        if t == "":
            op = e["official_pos"][i]
            if path_move[i] < rules["barely_moves_pos"] and rotation[i] < np.deg2rad(rules["barely_moves_ang_deg"]):
                t = "barely_moves"
            elif (len(op) > w and op[:-w].min() <= op[-w:].min()
                  and (op[0] - op.min()) >= rules["stall_gain"] * op[0]):
                t = "stall"
            else:
                t = "far"
        types.append(t)

    first = np.where(success, step_ok.argmax(1) + 1, -1)
    return pd.DataFrame({
        "success": success,
        "first_success_step": first,
        "block_only_success": block_ok.any(1),
        "final_official_pos": e["official_pos"][:, -1],
        "final_pusher_pos": e["pusher_pos"][:, -1],
        "final_block_pos": e["block_pos"][:, -1],
        "final_block_ang_deg": np.rad2deg(e["block_ang"][:, -1]),
        "init_block_pos": e["block_pos"][:, 0],
        "init_block_ang_deg": np.rad2deg(e["block_ang"][:, 0]),
        "best_official_pos": e["official_pos"].min(1),
        "block_net_move": net_move,
        "block_path_move": path_move,
        "failure_type": types,
    })


# Hand labels (notebooks/LeWorldModel_PushT_Colab.ipynb, seed 42, from videos) -> state types that agree.
HAND_TO_STATE = {
    "A": {"near_miss", "pusher_only"},   # gets close but not close enough (often only the pusher fails)
    "F": {"pusher_only"},                # block on goal from the start, pusher misses
    "B": {"wrong_angle", "near_miss"},   # angle over 20 deg
    "D": {"pushed_away"},
    "C": {"stall", "far"},
    "G": {"barely_moves"},
}


def compare_with_hand_labels(episodes: pd.DataFrame, hand: pd.DataFrame) -> pd.DataFrame:
    """Join an eval's episodes.csv with the hand labels; adds `agrees`.

    Hand labels came from a separate run of the same seed, and about one episode flips between
    reruns, so a few rows can be success in one and failure in the other.
    """
    m = hand.merge(episodes[["episode", "success_evaluator", "failure_type", "final_block_pos",
                             "final_pusher_pos", "final_block_ang_deg"]], on="episode", how="left")
    m["agrees"] = [ft in HAND_TO_STATE.get(h, set()) for h, ft in zip(m["hand_label"], m["failure_type"])]
    return m
