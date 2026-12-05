"""
test_samplers.py -- Analytic correctness tests for both samplers.

Idea: for GAUSSIAN data  x0 ~ N(mu, sigma^2 I)  the optimal networks have
closed forms, so we can bypass training entirely and test the SAMPLERS in
isolation. If a sampler fed with the exact optimum does not reproduce
N(mu, sigma^2), the sampler math is wrong.

1. Flow matching. With X_t = (1-t) X0 + t X1, X0 ~ N(0,I), X1 ~ N(mu, s^2):
   X_t ~ N(t mu, c_t^2),  c_t^2 = (1-t)^2 + t^2 s^2.
   The optimal velocity is the conditional expectation
     u*(x,t) = E[X1 - X0 | X_t = x]
             = mu + [ (t s^2 - (1-t)) / c_t^2 ] * (x - t mu).
   (Derivation: (X1-X0, X_t) are jointly Gaussian; apply the standard
    conditional-expectation formula E[A|B] = EA + Cov(A,B)/Var(B) (B - EB).)

2. DDPM. With x_k = sqrt(ab_k) x0 + sqrt(1-ab_k) eps:
   x_k ~ N(sqrt(ab_k) mu, ab_k s^2 + 1 - ab_k), and
     eps*(x,k) = E[eps | x_k = x]
               = sqrt(1-ab_k) / (ab_k s^2 + 1 - ab_k) * (x - sqrt(ab_k) mu).

Expected outcomes (and what they teach us):
  * FM sampler and FULL-length DDPM sampler must reproduce N(mu, sigma^2)
    to within Monte-Carlo error -> strict tolerance.
  * STRIDED DDPM systematically UNDER-disperses even with the optimal
    network: the posterior update plugs in the point estimate x0_hat and
    ignores Var(x0 | x_k), which is no longer negligible for large strides.
    This is an inherent property of strided DDPM sampling (one reason
    few-step diffusion sampling degrades; cf. our RQ3/5 experiment), not a
    bug -- the test asserts the deficit is bounded and shrinks as the
    number of steps grows.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.flow_matching import sample_ode
from src.ddpm import DDPM

MU, SIGMA = 2.0, 0.5
N = 20000


class OptimalFlowNet:
    """Exact optimal FM velocity for Gaussian target N(MU, SIGMA^2)."""

    def eval(self):
        return self

    def __call__(self, x, t):
        t = t.reshape(-1, *([1] * (x.dim() - 1)))
        ct2 = (1 - t) ** 2 + (t * SIGMA) ** 2
        return MU + (t * SIGMA ** 2 - (1 - t)) / ct2 * (x - t * MU)


class OptimalEpsNet:
    """Exact optimal DDPM noise predictor for Gaussian target."""

    def __init__(self, ddpm):
        self.ab = ddpm.alphabar
        self.K = ddpm.n_steps

    def eval(self):
        return self

    def __call__(self, x, t):
        # invert t = (k+1)/K used by DDPM.sample
        k = (t[0] * self.K - 1).round().long().clamp(0, self.K - 1)
        ab = self.ab[k]
        var = ab * SIGMA ** 2 + 1 - ab
        return torch.sqrt(1 - ab) / var * (x - torch.sqrt(ab) * MU)


def test_flow_sampler():
    torch.manual_seed(0)
    y = sample_ode(OptimalFlowNet(), N, (1,), n_steps=100)
    m, s = y.mean().item(), y.std().item()
    print(f"FM   sampler: mean {m:.4f} (target {MU}), std {s:.4f} (target {SIGMA})")
    assert abs(m - MU) < 0.02 and abs(s - SIGMA) < 0.02


def test_ddpm_sampler_full():
    torch.manual_seed(0)
    ddpm = DDPM(n_steps=1000)
    y = ddpm.sample(OptimalEpsNet(ddpm), N, (1,))
    m, s = y.mean().item(), y.std().item()
    print(f"DDPM sampler (full 1000 steps): mean {m:.4f} (target {MU}), "
          f"std {s:.4f} (target {SIGMA})")
    assert abs(m - MU) < 0.03 and abs(s - SIGMA) < 0.03


def test_ddpm_sampler_strided_underdispersion():
    torch.manual_seed(0)
    ddpm = DDPM(n_steps=1000)
    net = OptimalEpsNet(ddpm)
    stds = []
    for steps in [20, 100]:
        y = ddpm.sample(net, N, (1,), n_steps=steps)
        m, s = y.mean().item(), y.std().item()
        stds.append(s)
        print(f"DDPM sampler ({steps:4d} steps): mean {m:.4f} (target {MU}), "
              f"std {s:.4f} (target {SIGMA}, under-dispersion expected)")
        assert abs(m - MU) < 0.03          # mean must still be right
        assert SIGMA * 0.75 < s <= SIGMA * 1.01   # bounded deficit
    assert stds[1] > stds[0]               # more steps -> less deficit


if __name__ == "__main__":
    test_flow_sampler()
    test_ddpm_sampler_full()
    test_ddpm_sampler_strided_underdispersion()
    print("all sampler tests passed")
