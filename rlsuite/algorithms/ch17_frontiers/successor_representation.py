"""Successor representation learned by TD.

Book:         Relates to S&B §17.1: it is the set of GVFs whose cumulants are state indicators.
Rule:         M(S,.) <- M(S,.) + alpha [1_S + gamma M(S',.) - M(S,.)];  r(S) <- r(S) + alpha_r [R - r(S)];  V = M r.
Convergence:  Every column is a TD(0) problem, so M -> (I - gamma P_pi)^-1 with probability one.
Cost:         O(S) per step and O(S^2) memory: between model-free (O(1)) and model-based planning.
Pitfalls:     M belongs to one policy. New rewards are evaluated at once, but the optimal policy for them is not
              found, only one step of policy improvement over pi.
Use when:     Rewards change while dynamics and policy stay the same; transfer; analysis of representations.
Beyond S&B:   Dayan (1993). Successor features and generalised policy improvement (Barreto et al., 2017) give
              transfer guarantees. M is the matrix of discounted future occupancy that also appears in
              Bertsekas's lambda-policy iteration and in the policy gradient theorem.
"""

import numpy as np

from ...approach_utils.online import TabularPrediction
from ...core.registry import register


@register("successor_representation", book="ext 17.1", kind="prediction", needs=("discrete", "policy"),
          tags=("td", "transfer", "gvf"))
class SuccessorRepresentation(TabularPrediction):
    def __init__(self, n_states, *args, alpha_r=0.1, **kwargs):
        super().__init__(n_states, *args, **kwargs)
        self.M, self.r, self.alpha_r = np.eye(n_states), np.zeros(n_states), alpha_r

    def _update(self, s, a, r, s2, a2, done):
        target = 0.0 if done else self.gamma * self.M[s2]
        delta = target - self.M[s]
        delta[s] += 1.0
        self.M[s] += self._alpha(s) * self.rho * delta
        self.r[s] += self.alpha_r * self.rho * (r - self.r[s])

    def value(self, obs):
        return float(self.M[int(obs)] @ self.r)

    def values(self, r=None) -> np.ndarray:
        """V of the policy for a given vector of expected rewards per state; the learned one by default."""
        return self.M @ (self.r if r is None else r)
