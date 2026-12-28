"""Gittins index: the Bayes-optimal policy for discounted Bernoulli bandits.

Book:         S&B §2.10 names Gittins indices as the Bayesian solution of the exploration problem.
Rule:         Each arm has a posterior Beta(a, b). Its index is the constant reward g that makes one
              indifferent between playing the arm (with optimal stopping) and earning g for ever. Play the
              largest index. The k-armed problem thus decouples into k one-armed stopping problems.
Convergence:  Exactly optimal for the discounted Bayesian objective (Gittins, 1979; proofs by Whittle, 1980,
              and Weber, 1992). Learning is incomplete: the policy may stop exploring for good, which is
              optimal given discounting but gives linear undiscounted regret.
Cost:         The index table is computed once by calibration: O(grid * H^2) for posteriors with up to H
              observations; then O(k) per play. The error decays like gamma^H.
Pitfalls:     Optimality fails with switching costs, dependent arms, arms that change when not played, or
              finite horizons. The prior is part of the solution. Truncation at H biases indices downwards.
Use when:     Few arms, trusted priors and real discounting, such as clinical trials or project selection.
Beyond S&B:   Bertsekas, Dynamic Programming and Optimal Control, treats multiarmed bandits and index rules
              as DP problems. Whittle (1988) indices extend them heuristically to restless bandits.
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.policies import argmax
from ...core.registry import register


def gittins_table(gamma: float, horizon: int, grid: int = 200) -> np.ndarray:
    """G[s, f] for a Beta(1+s, 1+f) posterior with s + f < horizon.

    Backward induction over the number of observations, for all calibration rewards g at once.
    """
    g = np.linspace(0.0, 1.0, grid + 1)[1:-1]
    safe = g / (1.0 - gamma)
    G = np.zeros((horizon, horizon))
    n = horizon  # at the boundary, assume the mean stays known for ever
    s = np.arange(n + 1)
    mean = (1 + s) / (2 + n)
    V = np.maximum(mean[:, None] / (1 - gamma), safe)
    for n in range(horizon - 1, -1, -1):
        s = np.arange(n + 1)
        p = ((1 + s) / (2 + n))[:, None]
        risky = p * (1 + gamma * V[1:n + 2]) + (1 - p) * gamma * V[:n + 1]
        # The advantage of the risky arm decreases in g; interpolate its zero.
        adv = risky - safe
        k = np.clip((adv > 0).sum(1), 1, len(g) - 1)
        lo, hi = adv[s, k - 1], adv[s, k]
        w = np.clip(lo / np.where(lo > hi, lo - hi, 1.0), 0.0, 1.0)
        G[s, n - s] = g[k - 1] + w * (g[k] - g[k - 1])
        V = np.maximum(risky, safe)
    return G


@register("gittins_bandit", book="ext 2.10", kind="bandit", tags=("bayesian", "optimal", "discounted"))
class GittinsIndex(BanditAgent):
    def __init__(self, k, *, gamma=0.95, horizon=150, seed=None):
        super().__init__(k, seed=seed)
        self.G, self.horizon = gittins_table(gamma, horizon), horizon
        self.S = np.zeros(k, np.int64)

    def _index(self):
        F = self.N - self.S
        mean = (1 + self.S) / (2 + self.N)
        inside = self.N < self.horizon
        return np.where(inside, self.G[np.where(inside, self.S, 0), np.where(inside, F, 0)], mean)

    def _choose(self, obs):
        return argmax(self._index(), self.rng)

    def _learn(self, obs, a, r):
        if r not in (0.0, 1.0):
            raise ValueError("the Gittins table is computed for rewards in {0, 1}")
        self.S[a] += int(r)
        self.Q = (1 + self.S) / (2 + self.N)
