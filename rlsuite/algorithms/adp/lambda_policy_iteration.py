"""Lambda-policy iteration.

Book:         Extends S&B §4.6 and §12.1. Source: Bertsekas & Ioffe (1996); Bertsekas & Tsitsiklis (1996), Ch. 2.
Rule:         pi_k greedy w.r.t. v_k;  v_{k+1} = T_pi^(lam) v_k = v_k + (I - gamma lam P_pi)^-1 (T_pi v_k - v_k).
              lam = 0 is value iteration, lam = 1 is policy iteration.
Convergence:  To v* for gamma < 1 and every lam in [0, 1]. Once the policy is optimal, the error contracts by
              gamma (1-lam) / (1 - gamma lam) per iteration.
Cost:         One linear solve per iteration, O(S^3). The system is better conditioned than that of policy
              iteration, as its discount is gamma lam, so iterative solvers are fast.
Pitfalls:     Exact solves make it no cheaper than policy iteration. The benefit appears in simulation, where
              smaller lam reduces the variance of the evaluation.
Use when:     To study what lam does without sampling noise; as the exact counterpart of TD(lambda) control.
Beyond S&B:   Bertsekas (2018) identifies the lam-step with the proximal algorithm of convex optimisation.
              Scherrer (2013) gives error bounds for the approximate version.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("lambda_policy_iteration", book="ext 4.6", kind="solver", needs=("model",),
          tags=("exact", "bertsekas", "lambda"))
class LambdaPolicyIteration(Planner):
    def __init__(self, mdp, *, lam=0.7, tol=1e-10, max_iterations=100_000, seed=None):
        super().__init__(mdp, seed=seed)
        self.lam, self.tol, self.max_iterations = lam, tol, max_iterations

    def _solve(self):
        mdp, v, residuals = self.mdp, np.zeros(self.mdp.n_states), []
        I = np.eye(mdp.n_states)
        for _ in range(self.max_iterations):
            q = mdp.q_from_v(v)
            residual = q.max(1) - v
            residuals.append(float(np.abs(residual).max()))
            if residuals[-1] < self.tol:
                break
            P, _ = mdp.under_policy(greedy_policy(q))
            v = v + np.linalg.solve(I - mdp.gamma * self.lam * P, residual)
        return Solution(v, q, greedy_policy(q), len(residuals), residuals)
