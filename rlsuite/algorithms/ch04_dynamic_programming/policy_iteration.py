"""Policy iteration (Howard, 1960).

Book:         S&B §4.2 and §4.3.
Rule:         Evaluate v_pi exactly, then set pi(s) = argmax_a q_pi(s, a); stop when pi is unchanged.
Convergence:  Policies improve strictly until optimal, so it ends after finitely many steps. It is Newton's
              method on the Bellman equation v = Tv (Puterman & Brumelle, 1979), hence superlinear near the
              solution. For fixed gamma it is strongly polynomial (Ye, 2011); the usual count is 5 to 20.
Cost:         O(S^3 + S^2 A) per iteration with a direct solve. This is the drawback for large S.
Pitfalls:     Ties can make a naive stability test loop for ever (S&B Exercise 4.4); here an action changes
              only if it is better by `tol`. With gamma = 1 the initial policy must be proper, otherwise
              v_pi is infinite and the linear system singular. The start here is uniform random, which is
              proper whenever some policy is.
Use when:     S up to a few thousand and gamma close to 1, where value iteration crawls.
Beyond S&B:   Bertsekas (2020, 2022) builds on the Newton view: one-step lookahead on any approximate value J
              is a Newton step from J, which explains why AlphaZero-style online play is far better than its
              offline network. See adp/lookahead_rollout.py and optimistic variants in modified_policy_iteration.py.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.registry import register


@register("policy_iteration", book="4.3", kind="solver", needs=("model",), tags=("exact",))
class PolicyIteration(Planner):
    def __init__(self, mdp, *, policy=None, tol=1e-9, max_iterations=1000, seed=None):
        super().__init__(mdp, seed=seed)
        self.initial, self.tol, self.max_iterations = policy, tol, max_iterations

    def _solve(self):
        nS, nA = self.mdp.n_states, self.mdp.n_actions
        policy = np.full((nS, nA), 1.0 / nA) if self.initial is None else np.asarray(self.initial, float)
        residuals, v_old = [], np.zeros(nS)
        for _ in range(self.max_iterations):
            v = self.mdp.evaluate(policy)
            q = self.mdp.q_from_v(v)
            residuals.append(float(np.abs(v - v_old).max()))
            v_old = v
            deterministic = policy.max(1) == 1.0
            current = np.where(deterministic, q[np.arange(nS), policy.argmax(1)], -np.inf)
            improve = q.max(1) > current + self.tol
            if not improve.any():
                break
            policy = np.where(improve[:, None], np.eye(nA)[q.argmax(1)], policy)
        return Solution(v, q, policy, len(residuals), residuals)
