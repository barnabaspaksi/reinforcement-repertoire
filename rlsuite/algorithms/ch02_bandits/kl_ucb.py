"""KL-UCB: confidence bounds from the Kullback-Leibler divergence, for rewards in [0, 1].

Book:         Extends S&B §2.7. Garivier & Cappe (2011); Cappe et al. (2013).
Rule:         U_a = max{q in [0,1] : N_a kl(Q_a, q) <= ln t + c ln ln t}, play argmax U_a, with
              kl(p, q) = p ln(p/q) + (1-p) ln((1-p)/(1-q)).
Convergence:  limsup regret / ln T = sum_a d_a / kl(mu_a, mu*), the Lai-Robbins constant for Bernoulli arms, so
              it is asymptotically optimal. By Pinsker's inequality the bound is never worse than UCB1's.
Cost:         O(k) bisections per play, a few dozen times slower than UCB1.
Pitfalls:     The advantage comes from means near 0 or 1; around 1/2 it is close to UCB1. Rewards must be
              rescaled into [0, 1]. For bounded rewards that are not Bernoulli it is valid but conservative.
Use when:     Rare-event rewards such as click-through or failure rates.
Beyond S&B:   Lai & Robbins (1985) for the lower bound; Lattimore & Szepesvari (2020), Ch. 10.
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.policies import argmax
from ...core.registry import register


def bernoulli_kl(p, q):
    p, q = np.clip(p, 1e-12, 1 - 1e-12), np.clip(q, 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


@register("kl_ucb_bandit", book="ext 2.7", kind="bandit", tags=("optimism", "regret"))
class KLUCB(BanditAgent):
    def __init__(self, k, *, c=0.0, seed=None):
        super().__init__(k, seed=seed)
        self.c = c

    def _upper(self):
        t = self.t + 1
        level = (np.log(t) + self.c * np.log(max(np.log(t), 1.0))) / self.N
        lo, hi = self.Q.copy(), np.ones(self.k)
        for _ in range(30):  # vectorised bisection; kl(Q, .) increases on [Q, 1]
            mid = (lo + hi) / 2
            inside = bernoulli_kl(self.Q, mid) <= level
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        return lo

    def _choose(self, obs):
        if (self.N == 0).any():
            return argmax(-self.N.astype(float), self.rng)
        return argmax(self._upper(), self.rng)

    def _learn(self, obs, a, r):
        if not 0.0 <= r <= 1.0:
            raise ValueError("KL-UCB needs rewards in [0, 1]")
        self.Q[a] += (r - self.Q[a]) / self.N[a]
