"""Evaluation runner: one (model, planner, eval seed) -> per-episode results with simulator state.

Start states are drawn exactly like le-wm's eval.py at the pinned commit (same RNG calls on
the same dataset), so with the released checkpoint and the released CEM it reproduces the
official evaluator, and every model sees the same start states for a given eval seed.

On top of the official success flag it logs, at every env step, the Push-T state
(pusher x, y, block x, y, block angle, pusher vx, vy) and the goal state, so failure types
and block-only success are computed from the simulator, not from video pixels.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf

from . import failures
from .runs import CONFIGS, Eval, grid, upstream_dir


def _state_from_infos(infos: dict) -> np.ndarray:
    """(n_envs, 7) current state from World.infos (last history frame)."""
    if "state" in infos:
        s = np.asarray(infos["state"])
    else:
        s = np.concatenate([np.asarray(infos["pos_agent"]), np.asarray(infos["block_pose"]),
                            np.asarray(infos["vel_agent"])], axis=-1)
    while s.ndim > 2:
        s = s[:, -1]
    return s.astype(np.float64)


def _goal_from_infos(infos: dict) -> np.ndarray:
    g = np.asarray(infos["goal_state"])
    while g.ndim > 2:
        g = g[:, -1]
    return g.astype(np.float64)


class StateRecorder:
    """Wraps World._run so every env step also records state, goal and the success flag."""

    def __init__(self, world):
        self.states, self.terms, self.goal = [], [], None
        orig = world._run

        def _run(*args, on_step=None, **kwargs):
            self.states.append(_state_from_infos(world.infos))  # state before the first action

            def wrapped(w):
                if on_step:
                    on_step(w)
                self.states.append(_state_from_infos(w.infos))
                self.terms.append(np.asarray(w.terminateds, dtype=bool).copy())
                if self.goal is None:
                    self.goal = _goal_from_infos(w.infos)

            return orig(*args, on_step=wrapped, **kwargs)

        world._run = _run

    def arrays(self):
        # states: (n_envs, T+1, 7), terminated: (n_envs, T)
        return np.stack(self.states, 1), np.stack(self.terms, 1), self.goal


def evaluate(ev: Eval, checkpoint: str, num_eval: int | None = None, video: bool = False,
             planner_overrides: dict | None = None, device: str = "cuda") -> dict:
    sys.path.insert(0, str(upstream_dir()))
    import hydra
    import stable_worldmodel as swm
    import torch
    from sklearn import preprocessing
    import eval as lewm_eval  # le-wm/eval.py: img_transform, get_dataset, get_episodes_length

    g = grid()
    num_eval = num_eval or g["episodes_per_eval_seed"]
    cfg = OmegaConf.load(upstream_dir() / "config" / "eval" / "pusht.yaml")
    cfg = OmegaConf.merge(cfg, {"seed": ev.eval_seed, "policy": checkpoint,
                                "eval": {"num_eval": num_eval, "dataset_name": "pusht_expert_train"},
                                "cache_dir": os.environ.get("LOCAL_DATASET_DIR")})
    cfg.pop("defaults", None)
    planner_cfg = yaml.safe_load((CONFIGS / "planner" / f"{ev.planner}.yaml").read_text())
    planner_cfg.update({"seed": ev.eval_seed, "device": device, **(planner_overrides or {})})

    out_dir = ev.dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- below mirrors le-wm eval.py run()
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    cfg.world.num_envs = num_eval
    world = swm.World(**cfg.world, image_shape=(224, 224))
    transform = {"pixels": lewm_eval.img_transform(cfg), "goal": lewm_eval.img_transform(cfg)}
    dataset = lewm_eval.get_dataset(cfg, cfg.eval.dataset_name)
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col), return_index=True)
    process = {}
    for c in cfg.dataset.keys_to_cache:
        if c == "pixels":
            continue
        proc = preprocessing.StandardScaler()
        data = dataset.get_col_data(c)
        proc.fit(data[~np.isnan(data).any(axis=1)])
        process[c] = proc
        if c != "action":
            process[f"goal_{c}"] = proc

    # Global RNGs seeded with the eval seed, in case anything in the policy/world draws from
    # them. Start states (own numpy Generator) and CEM samples (solver's own torch Generator,
    # planner seed = eval seed) are seeded separately, exactly as upstream.
    import random
    random.seed(ev.eval_seed)
    np.random.seed(ev.eval_seed)
    torch.manual_seed(ev.eval_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = swm.wm.utils.load_pretrained(checkpoint).to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    solver = hydra.utils.instantiate(planner_cfg, model=model)
    policy = swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(**cfg.plan_config),
                                         process=process, transform=transform)

    lengths = lewm_eval.get_episodes_length(dataset, ep_indices)
    max_start = dict(zip(ep_indices, lengths - cfg.eval.goal_offset_steps - 1))
    max_start_row = np.array([max_start[e] for e in dataset.get_col_data(col)])
    valid = np.nonzero(dataset.get_col_data("step_idx") <= max_start_row)[0]
    rng = np.random.default_rng(cfg.seed)
    rows = np.sort(valid[rng.choice(len(valid) - 1, size=num_eval, replace=False)])
    eval_episodes = dataset.get_row_data(rows)[col]
    eval_start = dataset.get_row_data(rows)["step_idx"]

    world.set_policy(policy)
    rec = StateRecorder(world)
    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset, start_steps=eval_start.tolist(), goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget, episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=(out_dir / "videos") if video else None,
    )
    seconds = time.time() - t0

    # ---- our additions
    states, terminated, goal = rec.arrays()
    np.savez_compressed(out_dir / "states.npz", states=states, terminated=terminated, goal=goal,
                        dataset_episode=np.asarray(eval_episodes), start_step=np.asarray(eval_start))
    ep = failures.episode_table(states, goal)
    ep.insert(0, "episode", np.arange(1, num_eval + 1))  # episode n = env_{n-1}.mp4
    ep.insert(1, "dataset_episode", np.asarray(eval_episodes))
    ep.insert(2, "start_step", np.asarray(eval_start))
    ep["success_evaluator"] = np.asarray(metrics["episode_successes"], dtype=bool)
    mismatch = int((ep["success_evaluator"] != ep["success"]).sum())
    ep.to_csv(out_dir / "episodes.csv", index=False)

    summary = {
        "eval_id": ev.id, "run_id": ev.run_id, "planner": ev.planner, "eval_seed": ev.eval_seed, "tag": ev.tag,
        "checkpoint": checkpoint, "episodes": num_eval,
        "success_rate": float(ep["success_evaluator"].mean() * 100),
        "block_only_success_rate": float(ep["block_only_success"].mean() * 100),
        "failure_types": ep.loc[~ep["success_evaluator"], "failure_type"].value_counts().to_dict(),
        "state_vs_evaluator_mismatches": mismatch,
        "seconds": round(seconds, 1),
        "upstream_commit": g["upstream"]["commit"],
        "planner_config": planner_cfg,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    OmegaConf.save(cfg, out_dir / "eval_config.yaml")

    # small outputs go into the repo too
    ev.repo_dir.mkdir(parents=True, exist_ok=True)
    for f in ("episodes.csv", "summary.json"):
        (ev.repo_dir / f).write_bytes((out_dir / f).read_bytes())
    print(json.dumps({k: summary[k] for k in ("eval_id", "success_rate", "block_only_success_rate",
                                              "failure_types", "state_vs_evaluator_mismatches")}, indent=2))
    return summary
