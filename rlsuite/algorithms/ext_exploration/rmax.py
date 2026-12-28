"""R-max: optimism in the face of uncertainty with a learned model.

Book:         Extends S&B §8.3 and §2.6. Source: Brafman & Tennenholtz (2002).
Rule:         Pairs visited fewer than m times are unknown and valued at r_max/(1-gamma). Others use the empirical
              model. Act greedily in this optimistic MDP and replan whenever a pair becomes known.
Convergence:  PAC-MDP: with m of order S/(eps^2 (1-gamma)^4) up to logs, all but polynomially many steps are eps-optimal
              with high probability (Kakade, 2003; Strehl et al., 2009).
Cost:         One value iteration per newly known pair, at most S A times; O(S^2 A) memory.
Pitfalls:     The theoretical m is far too cautious; values of 1 (deterministic) to 20 are typical. Every reachable
              pair gets explored, relevant or not. It needs a bound on the reward and gamma < 1.
Use when:     Small MDPs in which directed exploration matters, e.g. long chains with distant rewards.
Beyond S&B:   Kearns & Singh (2002), E3. Interval estimation and UCBVI replace the hard threshold by bonuses
              of order 1/sqrt(n) and have regret bounds that match lower bounds (Azar et al., 2017).
"""

import numpy as np

from ...approach_utils.count_model import CountModel, solve_model
from ...approach_utils.online import TabularControl
from ...approach_utils.policies import argmax
from ...core.registry import register


@register("rmax", book="ext 8.3", kind="control", needs=("discrete",),
          tags=("model-based", "exploration", "optimism", "pac"))
class RMax(TabularControl):
    def __init__(self, n_states, n_actions, *, r_max=1.0, m=5, gamma=0.95, seed=None):
        if gamma >= 1.0:
            raise ValueError("R-max needs gamma < 1")
        super().__init__(n_states, n_actions, gamma=gamma, q0=r_max / (1 - gamma), seed=seed)
        self.m, self.v_max, self.model = m, r_max / (1 - gamma), CountModel(n_states, n_actions)

    def _select(self, s, obs):
        return argmax(self.Q[s], self.rng)

    def _update(self, s, a, r, s2, a2, done):
        self.N[s, a] += 1
        if self.N[s, a] <= self.m:
            self.model.add(s, a, r, s2, done)
        if self.N[s, a] == self.m:
            n = np.maximum(self.model.n, 1)
            self.Q = solve_model(self.model.counts / n[..., None], self.model.reward_sum / n, self.gamma,
                                 self.Q.max(1), self.N < self.m, self.v_max)
