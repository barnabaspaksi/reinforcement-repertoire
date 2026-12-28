"""Epsilon-greedy action values for k-armed bandits.

Book:         S&B §2.2 to §2.5 (simple bandit algorithm, §2.4; constant step size, eq. 2.5; Exercise 2.7).
Rule:         Q(A) <- Q(A) + a_n [R - Q(A)], with A greedy with probability 1-eps and uniform otherwise.
              alpha="1/n" is the sample average. `unbiased=True` uses alpha/o_n with
              o_n = o_{n-1} + alpha (1 - o_{n-1}), which removes the initial bias of a constant step.
Convergence:  Sample averages converge to q*(a) for every arm, since each is tried infinitely often. A
              constant alpha does not converge: it tracks, with weight (1-alpha)^i on the reward i pulls ago.
Cost:         O(k) time and memory per play.
Pitfalls:     Constant eps has linear regret, at least eps * (mean gap) per play. eps_t = c k / (d^2 t) gives
              logarithmic regret (Auer et al., 2002), but needs a lower bound d on the smallest gap.
              Exploration ignores uncertainty, so clearly bad arms are still tried.
Use when:     A baseline, drifting rewards (constant alpha), or as the exploration rule inside control.
Beyond S&B:   Lai & Robbins (1985) show Omega(log T) regret is unavoidable; see ucb.py, kl_ucb.py and
              thompson_sampling.py. Lattimore & Szepesvari (2020), Ch. 6, treat explore-then-commit variants.
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.policies import argmax
from ...approach_utils.schedules import as_schedule
from ...core.registry import register


@register("epsilon_greedy_bandit", book="2.4", kind="bandit", tags=("action-value",))
class EpsilonGreedyBandit(BanditAgent):
    def __init__(self, k, *, epsilon=0.1, alpha="1/n", q0=0.0, unbiased=False, seed=None):
        super().__init__(k, seed=seed)
        self.epsilon, self.alpha, self.unbiased = as_schedule(epsilon), as_schedule(alpha), unbiased
        self.Q[:] = q0
        self.o = np.zeros(k)

    def _choose(self, obs):
        if self.rng.random() < self.epsilon(self.t + 1):
            return int(self.rng.integers(self.k))
        return argmax(self.Q, self.rng)

    def _learn(self, obs, a, r):
        alpha = self.alpha(int(self.N[a]))
        if self.unbiased:
            self.o[a] += alpha * (1.0 - self.o[a])
            alpha /= self.o[a]
        self.Q[a] += alpha * (r - self.Q[a])
