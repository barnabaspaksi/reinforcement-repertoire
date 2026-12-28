"""Value iteration.

Book:         S&B §4.4, eq. 4.10.
Rule:         v(s) <- max_a sum_{s',r} p(s',r|s,a)[r + gamma v(s')] for all s simultaneously.
Convergence:  T is a gamma-contraction in the sup norm: linear rate gamma, so about ln(1/eps)/(1-gamma) sweeps.
              With gamma = 1 it converges for stochastic shortest path problems in which some proper policy
              exists and every improper policy has infinite cost (Bertsekas & Tsitsiklis, 1991). The greedy
              policy is usually optimal long before the values are.
Cost:         O(S^2 A) per sweep, O(S A b) with b successors per pair.
Pitfalls:     Stopping when the change is below eps leaves an error up to eps gamma/(1-gamma), and the greedy
              policy can lose twice that. The McQueen-Porteus bounds (`bounds=True`) give two-sided bounds on
              v* from the smallest and largest change; their midpoint is a much better final estimate if the
              chain is aperiodic, since then the spread of the changes shrinks faster than gamma^k.
Use when:     Moderate gamma, or problems too large for linear solves.
Beyond S&B:   Bertsekas, Dynamic Programming and Optimal Control Vol. II, for bounds and shortest-path theory.
              On chain-like problems Gauss-Seidel orderings help; see asynchronous_value_iteration.py.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("value_iteration", book="4.4", kind="solver", needs=("model",), tags=("exact",))
class ValueIteration(Planner):
    """With `bounds=True` (needs gamma < 1 and no terminal states) stop when the bounds on v* are `tol` apart."""

    def __init__(self, mdp, *, tol=1e-10, max_sweeps=100_000, bounds=False, seed=None):
        super().__init__(mdp, seed=seed)
        if bounds and (mdp.gamma >= 1 or mdp.terminal.any()):
            raise ValueError("the McQueen-Porteus bounds need gamma < 1 and a continuing problem")
        self.tol, self.max_sweeps, self.bounds = tol, max_sweeps, bounds

    def _solve(self):
        mdp, v, residuals = self.mdp, np.zeros(self.mdp.n_states), []
        scale = mdp.gamma / (1 - mdp.gamma) if self.bounds else 0.0
        for _ in range(self.max_sweeps):
            new = mdp.q_from_v(v).max(1)
            diff = new - v
            v = new
            if self.bounds:  # v + scale*min(diff) <= v* <= v + scale*max(diff)
                residuals.append(float(scale * (diff.max() - diff.min())))
            else:
                residuals.append(float(np.abs(diff).max()))
            if residuals[-1] < self.tol:
                break
        if self.bounds:
            v = v + scale * (diff.max() + diff.min()) / 2
        q = mdp.q_from_v(v)
        return Solution(v, q, greedy_policy(q), len(residuals), residuals)
