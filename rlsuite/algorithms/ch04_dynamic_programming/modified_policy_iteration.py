"""Modified (optimistic) policy iteration: the generalized policy iteration family.

Book:         S&B §4.6 (generalized policy iteration); the box in §4.3 with truncated evaluation.
Rule:         pi_k greedy w.r.t. v_k; v_{k+1} = (T_{pi_k})^m v_k. m = 1 is value iteration, m = inf is policy
              iteration.
Convergence:  To v* for every m >= 1 when gamma < 1 (Puterman & Shin, 1978; Bertsekas & Tsitsiklis, 1996,
              Ch. 2). The rate per iteration improves with m up to that of policy iteration.
Cost:         O(S^2 A) for the greedy step plus m O(S^2) for the evaluation sweeps. Greedy steps dominate if A
              is large, so m of about 5 to 50 usually beats both extremes.
Pitfalls:     Unlike policy iteration the policies need not improve monotonically, unless T v_0 >= v_0. With
              asynchronous updates and a fixed greedy policy it can cycle (Williams & Baird, 1993).
Use when:     Default exact solver for medium to large sparse problems.
Beyond S&B:   Scherrer et al. (2015) give error propagation for the approximate version. Its lambda-weighted
              relative is adp/lambda_policy_iteration.py. Nearly all of model-free control is this scheme with
              sampled backups.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("modified_policy_iteration", book="4.6", kind="solver", needs=("model",), tags=("exact", "gpi"))
class ModifiedPolicyIteration(Planner):
    def __init__(self, mdp, *, m=10, tol=1e-10, max_iterations=100_000, seed=None):
        super().__init__(mdp, seed=seed)
        self.m, self.tol, self.max_iterations = m, tol, max_iterations

    def _solve(self):
        mdp, v, residuals = self.mdp, np.zeros(self.mdp.n_states), []
        for _ in range(self.max_iterations):
            q = mdp.q_from_v(v)
            policy = greedy_policy(q)
            tv = q.max(1)  # T v, the first of the m sweeps
            residuals.append(float(np.abs(tv - v).max()))
            v = tv
            if residuals[-1] < self.tol:
                break
            P, r = mdp.under_policy(policy)
            for _ in range(self.m - 1):
                v = r + mdp.gamma * P @ v
        q = mdp.q_from_v(v)
        return Solution(v, q, greedy_policy(q), len(residuals), residuals)
