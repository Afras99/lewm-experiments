"""Rate-matched CEM (Yin et al., arXiv 2611.41001), on top of stable_worldmodel's CEMSolver.

The released planner samples a different action for every env step inside each 5-step block:
horizon 5 x action_block 5 x 2 dims = 50 numbers per candidate on Push-T. Rate-matched CEM
samples one 2-dim action per block and holds it for the block: 5 x 2 = 10 numbers. Samples,
elites, iterations, variance init and cost are unchanged, and the plan handed back to the
policy has the usual (n_envs, horizon, action_block * action_dim) shape.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from stable_worldmodel.solver.cem import CEMSolver
from stable_worldmodel.solver.utils import prepare_init_action


def hold(block_actions: torch.Tensor, action_block: int) -> torch.Tensor:
    """(..., H, d) -> (..., H, action_block * d), repeating each block's action.

    The flat layout matches stable_worldmodel's (action_block, d) row-major grouping,
    i.e. [x, y, x, y, ...] for Push-T.
    """
    return block_actions.repeat(*([1] * (block_actions.ndim - 1)), action_block)


def reduce(flat_actions: torch.Tensor, action_block: int) -> torch.Tensor:
    """Inverse of `hold` for warm starts: average the actions inside each block."""
    *lead, H, D = flat_actions.shape
    return flat_actions.reshape(*lead, H, action_block, D // action_block).mean(-2)


class RateMatchedCEMSolver(CEMSolver):
    @property
    def block_dim(self) -> int:
        return self._action_dim  # per-step action dim (2 on Push-T)

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        start_time = time.time()
        k = self._config.action_block
        total_envs = len(next(iter(info_dict.values())))

        init_action = prepare_init_action(
            self.model, info_dict, init_action, self.horizon,
            n_envs=total_envs, action_dim=self.action_dim,
        )
        mean = torch.zeros(total_envs, self.horizon, self.block_dim, dtype=self.dtype)
        if init_action is not None:
            mean = reduce(init_action.to(self.dtype), k)
        var = self.var_scale * torch.ones_like(mean)
        mean, var = mean.to(self.device), var.to(self.device)
        costs_out = []

        for s in range(0, total_envs, self.batch_size):
            e = min(s + self.batch_size, total_envs)
            bs = e - s
            m, v = mean[s:e], var[s:e]
            infos = {}
            for key, val in info_dict.items():
                val = val[s:e]
                if torch.is_tensor(val):
                    dt = self.dtype if val.is_floating_point() else None
                    val = val.to(device=self.device, dtype=dt).unsqueeze(1).expand(bs, self.num_samples, *val.shape[1:])
                elif isinstance(val, np.ndarray):
                    val = np.repeat(val[:, None, ...], self.num_samples, axis=1)
                infos[key] = val

            for _ in range(self.n_steps):
                cand = torch.randn(bs, self.num_samples, self.horizon, self.block_dim,
                                   generator=self.torch_gen, device=self.device, dtype=self.dtype)
                cand = cand * v.unsqueeze(1) + m.unsqueeze(1)
                cand[:, 0] = m
                costs = self.model.get_cost(infos, hold(cand, k))
                top_vals, top_idx = torch.topk(costs, k=self.topk, dim=1, largest=False)
                rows = torch.arange(bs, device=self.device).unsqueeze(1).expand(-1, self.topk)
                elites = cand[rows, top_idx]
                m, v = elites.mean(1), elites.std(1)
            mean[s:e], var[s:e] = m, v
            costs_out.extend(top_vals.mean(1).cpu().tolist())

        actions = hold(mean, k).detach().cpu()
        print(f"Rate-matched CEM solve time: {time.time() - start_time:.4f} seconds")
        return {"costs": costs_out, "actions": actions, "mean": [actions], "var": [hold(var, k).cpu()]}
