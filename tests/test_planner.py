import torch
from types import SimpleNamespace
from gymnasium.spaces import Box
from lewm_harness.planners import RateMatchedCEMSolver, hold, reduce


def test_hold_layout():
    a = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    h = hold(a, 3)
    assert h.tolist() == [[[1, 2, 1, 2, 1, 2], [3, 4, 3, 4, 3, 4]]]
    assert torch.equal(reduce(h, 3), a)


class Quadratic(torch.nn.Module):
    """Cost = distance of every held action to a target; the optimum is exactly representable."""
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.target = torch.tensor([0.5, -0.3])

    def get_cost(self, info, cand):  # cand (B, S, H, 10)
        return (cand - self.target.repeat(5)).pow(2).sum((-1, -2))


def test_rate_matched_cem_converges_and_holds():
    s = RateMatchedCEMSolver(Quadratic(), num_samples=200, topk=20, n_steps=20, device="cpu", seed=0)
    s.configure(action_space=Box(-1, 1, (1, 2)), n_envs=2,
                config=SimpleNamespace(horizon=5, action_block=5, receding_horizon=5))
    out = s.solve({"x": torch.zeros(2, 1)})
    a = out["actions"]
    assert a.shape == (2, 5, 10)
    blocks = a.reshape(2, 5, 5, 2)
    assert torch.allclose(blocks, blocks[:, :, :1].expand_as(blocks))  # one action per block
    assert torch.allclose(blocks[..., 0, :], torch.tensor([0.5, -0.3]), atol=0.05)
