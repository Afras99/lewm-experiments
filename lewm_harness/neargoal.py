"""Near-goal test: can a frozen model still tell a small error from the goal?

Goal states from validation episodes are shifted one thing at a time (block position, block angle or
pusher position). Each shifted state is rendered in the simulator without stepping the physics, encoded,
and given the planner's own cost: the squared distance between its embedding and the goal's embedding.
CEM only uses the order of the costs, so the outcome is how often a shift of d costs more than a shift
of d/2. The settings and the reading were written in results/EXPERIMENTS.md before any model was run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_split
from .runs import REPO, grid

GOALS = 300
GOAL_SEED = 2027
GOAL_OFFSET = 25                                   # the evaluator's goals are 25 steps after a start
LEVELS = (2, 4, 6, 8, 10, 15, 20, 30, 40)          # shifts tested: units for positions, degrees for the angle
SIZES = tuple(sorted({float(d) for d in LEVELS} | {d / 2 for d in LEVELS}))
FACTORS = {"block_pos": 8, "block_ang": 2, "pusher_pos": 8}   # directions per shift
TARGET = 0.90
OVERLAP_TOL = 0.5                                  # units of penetration: about 0.2 pixel in the 224 image
WALL = (5.0, 506.0)


def pick_goals(lengths, offsets, val_episodes, n: int = GOALS, seed: int = GOAL_SEED) -> pd.DataFrame:
    """One goal per validation episode, at a step the evaluator could use as a goal."""
    rng = np.random.default_rng(seed)
    lengths = np.asarray(lengths)
    ok = np.array([e for e in val_episodes if lengths[e] > GOAL_OFFSET])
    eps = np.sort(rng.choice(ok, size=n, replace=False))
    steps = np.array([rng.integers(GOAL_OFFSET, lengths[e]) for e in eps])
    return pd.DataFrame({"goal": np.arange(n), "episode": eps, "step": steps,
                         "row": np.asarray(offsets)[eps] + steps})


def shifted(state, factor: str, size: float, direction: int) -> np.ndarray:
    s = np.array(state, dtype=np.float64)
    a = 2 * np.pi * direction / FACTORS[factor]
    if factor == "block_ang":
        s[4] += np.deg2rad(size) * (1 if direction == 0 else -1)
    else:
        i = 2 if factor == "block_pos" else 0
        s[i:i + 2] += size * np.array([np.cos(a), np.sin(a)])
    return s


class Scene:
    """The Push-T simulator used only to place the bodies and draw them: physics is never stepped."""

    def __init__(self):
        from stable_worldmodel.envs.pusht.env import PushT
        self.env = PushT(resolution=224)
        self.env.reset(seed=0)
        for group, key, target in (("goal", "position", (256, 256)),):
            assert tuple(self.env.variation_space[group][key].value) == target

    def place(self, state) -> None:
        e = self.env
        e.agent.velocity = (0.0, 0.0)
        e.agent.position = tuple(map(float, state[:2]))
        e.block.angle = float(state[4])            # before the position, as in the simulator's _set_state
        e.block.position = tuple(map(float, state[2:4]))
        for b in (e.agent, e.block):
            e.space.reindex_shapes_for_body(b)

    def penetration(self) -> float:
        """How deep the pusher is inside the block, in units (0 or less: no overlap)."""
        circle = next(iter(self.env.agent.shapes))
        return max(circle.radius - s.point_query(self.env.agent.position).distance for s in self.env.block.shapes)

    def inside_walls(self) -> bool:
        lo, hi = WALL
        boxes = [s.bb for b in (self.env.agent, self.env.block) for s in b.shapes]
        return all(b.left >= lo and b.bottom >= lo and b.right <= hi and b.top <= hi for b in boxes)

    def valid(self) -> bool:
        return self.penetration() <= OVERLAP_TOL and self.inside_walls()

    def image(self) -> np.ndarray:
        return self.env.render()


def conditions() -> list[tuple[str, float, int]]:
    return [(f, d, k) for f, n in FACTORS.items() for d in SIZES for k in range(n)]


def build(h5_path, out_dir) -> pd.DataFrame:
    """Goals and every kept shifted image, once: all models are shown exactly the same pictures.
    Saves goals.csv, shifts.csv (one row per picture, direction -1 = the goal itself) and images.h5
    (lossless; the pictures do not fit in memory uncompressed)."""
    import h5py
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(REPO / grid()["train"]["split_file"])
    with h5py.File(h5_path, "r") as f:
        goals = pick_goals(f["ep_len"][:], f["ep_offset"][:], split["val_episodes"])
        states = np.stack([f["state"][r] for r in goals["row"]]).astype(np.float64)
    scene, rows = Scene(), []
    with h5py.File(out_dir / "images.h5", "w") as out:
        shape = (224, 224, 3)
        ds = out.create_dataset("images", (0, *shape), "u1", maxshape=(None, *shape), chunks=(1, *shape),
                                compression="gzip", compression_opts=1)
        for g, s in zip(goals["goal"], states):
            images = []
            for f_, d, k in [("goal", 0.0, -1)] + conditions():
                scene.place(s if f_ == "goal" else shifted(s, f_, d, k))
                if f_ == "goal" or scene.valid():
                    rows.append((g, f_, d, k))
                    images.append(scene.image())
            ds.resize(len(rows), axis=0)
            ds[len(rows) - len(images):] = np.stack(images)
    for i, c in enumerate(("pusher_x", "pusher_y", "block_x", "block_y", "block_angle")):
        goals[c] = states[:, i]
    shifts = pd.DataFrame(rows, columns=["goal", "factor", "shift", "direction"])
    goals.to_csv(out_dir / "goals.csv", index=False)
    shifts.to_csv(out_dir / "shifts.csv", index=False)
    return shifts


def embed(checkpoint: str, images, device: str = "cpu", batch: int = 64) -> np.ndarray:
    """Embeddings from the planner's own path: upstream's image transform and the model's encode().
    `images`: array or HDF5 dataset (n, 224, 224, 3), read one batch at a time."""
    import sys
    import torch
    from omegaconf import OmegaConf
    from .runs import upstream_dir
    sys.path.insert(0, str(upstream_dir()))
    import eval as lewm_eval
    import stable_worldmodel as swm
    tf = lewm_eval.img_transform(OmegaConf.create({"eval": {"img_size": 224}}))
    model = swm.wm.utils.load_pretrained(checkpoint).to(device).eval()
    model.requires_grad_(False)
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            x = torch.stack([tf(im) for im in images[i:i + batch]]).to(device)
            out.append(model.encode({"pixels": x[:, None]})["emb"][:, 0].float().cpu().numpy())
    return np.concatenate(out)


def costs(shifts: pd.DataFrame, emb: np.ndarray) -> np.ndarray:
    """Squared distance to the embedding of the same goal (JEPA.criterion), one per picture."""
    goal_row = shifts.index[shifts["factor"] == "goal"]
    ref = emb[goal_row][shifts["goal"].to_numpy()]      # goals are numbered 0..n-1 in order
    return ((emb.astype(np.float64) - ref) ** 2).sum(1)


def correct_share(shifts: pd.DataFrame, cost: np.ndarray) -> pd.DataFrame:
    """Per goal, kind and d in LEVELS: share of (d, d/2) pairs where d costs more.
    `all` = every pair of kept directions (main measure), `same` = the same direction only."""
    df = shifts.assign(cost=cost)
    rows = []
    for (g, f), x in df[df["factor"] != "goal"].groupby(["goal", "factor"]):
        by = {d: y.set_index("direction")["cost"] for d, y in x.groupby("shift")}
        for d in LEVELS:
            big, small = by.get(float(d)), by.get(d / 2)
            if big is None or small is None:
                continue
            win = big.to_numpy()[:, None] > small.to_numpy()[None]
            both = big.index.intersection(small.index)
            same = float((big[both] > small[both]).mean()) if len(both) else np.nan
            rows.append((g, f, d, float(win.mean()), same, win.size))
    return pd.DataFrame(rows, columns=["goal", "factor", "d", "all", "same", "pairs"])


def limit(curve: pd.Series, target: float = TARGET) -> float:
    """Smallest d ranked correctly at least `target` of the time; inf if none is."""
    ok = curve.index[curve.to_numpy() >= target]
    return float(min(ok)) if len(ok) else float("inf")


def _matrix(share: pd.DataFrame, factor: str, measure: str, n_goals: int) -> np.ndarray:
    x = share[share["factor"] == factor].pivot(index="goal", columns="d", values=measure)
    return x.reindex(index=range(n_goals), columns=list(LEVELS)).to_numpy()


def summarise(shares: dict[str, dict[int, pd.DataFrame]], n_goals: int = GOALS, measure: str = "all",
              reference: str = "s4", n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Curves with 95% intervals and the paired difference from S4. shares[size][train seed] = correct_share().
    Goal states are resampled, and train seeds too when a size has more than one."""
    rows, sizes = [], sorted(shares)
    for f in FACTORS:
        m = {s: np.stack([_matrix(x, f, measure, n_goals) for _, x in sorted(shares[s].items())]) for s in sizes}
        rng = np.random.default_rng(seed)
        boot = {s: np.empty((n_boot, len(LEVELS))) for s in sizes}
        for b in range(n_boot):
            w = np.bincount(rng.integers(n_goals, size=n_goals), minlength=n_goals)
            for s in sizes:
                a = m[s]
                x = np.nan_to_num(a[rng.integers(len(a), size=len(a))].mean(0) if len(a) > 1 else a[0])
                seen = ~np.isnan(a[0])                  # geometry only: the same goals for every model
                boot[s][b] = w @ x / (w @ seen)
        curves = {s: pd.Series(np.nanmean(m[s].mean(0), axis=0), index=LEVELS) for s in sizes}
        for s in sizes:
            lo, hi = np.percentile(boot[s], [2.5, 97.5], axis=0)
            for i, d in enumerate(LEVELS):
                r = {"size": s, "factor": f, "d": d, "seeds": len(m[s]), "goals": int((~np.isnan(m[s][0][:, i])).sum()),
                     "correct": curves[s][d], "lo": lo[i], "hi": hi[i], "limit": limit(curves[s])}
                if reference in sizes and s != reference:
                    dlo, dhi = np.percentile(boot[s][:, i] - boot[reference][:, i], [2.5, 97.5])
                    r |= {"minus_s4": curves[s][d] - curves[reference][d], "diff_lo": dlo, "diff_hi": dhi}
                rows.append(r)
    return pd.DataFrame(rows)


def grows(table: pd.DataFrame, factor: str, size: str = "s2", reference: str = "s4") -> bool | None:
    """The fixed rule: a larger limit than S4's, and a lower share at S4's limit with an interval that
    excludes zero. None if S4 never reaches the target, where the measure cannot answer."""
    t = table[table["factor"] == factor]
    ref, own = (t[t["size"] == s].set_index("d") for s in (reference, size))
    at = ref["limit"].iloc[0]
    if not np.isfinite(at):
        return None
    return bool(own["limit"].iloc[0] > at and own.loc[at, "diff_hi"] < 0)


def plot(tables: dict[str, pd.DataFrame], path) -> None:
    """One column per kind of shift; top row all direction pairs (main), bottom row same direction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colour = {"s4": "#257de0", "s3": "#00b894", "s2": "#f47230", "s1": "#6a4ce2"}
    marker = {"s4": "o", "s3": "s", "s2": "D", "s1": "^"}
    title = {"block_pos": "Block position", "block_ang": "Block angle", "pusher_pos": "Pusher position"}
    row = {"all": "All directions (main)", "same": "Same direction"}
    fig, axes = plt.subplots(len(tables), 3, figsize=(11, 3.6 * len(tables)), sharey=True, squeeze=False)
    x = np.arange(len(LEVELS))
    for r, (measure, t) in enumerate(tables.items()):
        for ax, f in zip(axes[r], FACTORS):
            for s in [s for s in colour if s in set(t["size"])]:
                y = t[(t["size"] == s) & (t["factor"] == f)].sort_values("d")
                ax.fill_between(x, y["lo"] * 100, y["hi"] * 100, color=colour[s], alpha=0.15, lw=0)
                ax.plot(x, y["correct"] * 100, color=colour[s], marker=marker[s], ms=5, lw=2, label=s.upper())
            ax.axhline(TARGET * 100, color="#52514e", lw=1, ls="--")
            ax.axvline(LEVELS.index(20), color="#52514e", lw=1, ls=":")
            ax.set_xticks(x, LEVELS)
            ax.set_title(title[f], fontsize=11, loc="left")
            ax.grid(axis="y", color="#e6e5e0", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if r == len(tables) - 1:
                ax.set_xlabel("Shift d (degrees)" if f == "block_ang" else "Shift d (units)")
        axes[r][0].set_ylabel(f"{row[measure]}\nd ranked above d/2 (%)")
    axes[0][0].legend(frameon=False, loc="lower right")
    fig.text(0.01, 0.005, "Dashed: 90%. Dotted: official limit of 20 units or 20 degrees. Bands: 95% bootstrap intervals.",
             fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(run_ids: list[str], work_dir, h5_path, device: str = "cpu") -> None:
    """Build the pictures once, encode them with each run, write results/near_goal/."""
    import h5py
    from .runs import Run
    if not (work_dir / "shifts.csv").exists():
        build(h5_path, work_dir)
    shifts, n_goals = pd.read_csv(work_dir / "shifts.csv"), len(pd.read_csv(work_dir / "goals.csv"))
    shares = {}
    for rid in run_ids:
        r, cache = Run.parse(rid), work_dir / f"emb_{rid}.npy"
        if not cache.exists():
            print(f"Encoding {len(shifts):,} pictures with {rid}", flush=True)
            with h5py.File(work_dir / "images.h5", "r") as f:
                np.save(cache, embed(r.checkpoint, f["images"], device))
        shares.setdefault(r.size, {})[r.seed] = correct_share(shifts, costs(shifts, np.load(cache)))
    out = REPO / "results" / "near_goal"
    out.mkdir(parents=True, exist_ok=True)
    (out / "goals.csv").write_bytes((work_dir / "goals.csv").read_bytes())
    pd.concat([x.assign(run=f"{s}_d100_t{t}") for s, d in shares.items() for t, x in d.items()]).round(4).to_csv(
        out / "per_goal.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    tables = {m: summarise(shares, n_goals, m) for m in ("all", "same")}
    pd.concat([t.assign(measure=m) for m, t in tables.items()]).round(4).to_csv(out / "curves.csv", index=False)
    plot(tables, out / "curves.png")
    for m, t in tables.items():
        print(f"\n{m}: smallest d ranked correctly {TARGET:.0%} of the time")
        print(t.drop_duplicates(["size", "factor"]).pivot(index="size", columns="factor", values="limit").to_string())
        if {"s2", "s4"} <= set(t["size"]):
            print("grows from S4 to S2:", {f: grows(t, f) for f in FACTORS})
