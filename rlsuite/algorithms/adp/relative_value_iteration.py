"""Relative value iteration for the average-reward criterion.

Book:         Exact counterpart of S&B §10.3. Source: White (1963); Bertsekas, DPOC Vol. II, Ch. 5.
Rule:         h <- (1-tau) h + tau T h - offset, with T undiscounted and the offset such that h(ref) = 0.
              Solves g + h(s) = max_a [r(s,a) + sum_s' p(s'|s,a) h(s')].
Convergence:  For unichain aperiodic problems (span contraction). Damping with tau < 1 makes every chain aperiodic
              without changing g or the optimal policies.
Cost:         O(S^2 A) per sweep.
Pitfalls:     If the optimal gain depends on the start (multichain) the equation above is wrong and the iteration
              does not settle. Terminal states make no sense here and are rejected.
Use when:     Continuing problems with known model, for the reward rate and for checking R-learning variants.
Beyond S&B:   The bounds min(Th - h) <= g <= max(Th - h) hold in every iteration (Odoni, 1969) and are used as
              the stopping rule. Puterman (1994), Ch. 8 and 9, covers the multichain theory.
"""

import numpy as np

from ...core.agent import Planner, Solution
from ...core.mdp import greedy_policy
from ...core.registry import register


@register("relative_value_iteration", book="ext 10.3", kind="solver", needs=("model",),
          tags=("exact", "bertsekas", "average-reward"))
class RelativeValueIteration(Planner):
    """`info["gain"]` is the optimal reward per step; V holds differential values, zero at `ref`."""

    def __init__(self, mdp, *, tau=0.9, ref=0, tol=1e-9, max_sweeps=100_000, seed=None):
        super().__init__(mdp, seed=seed)
        if mdp.terminal.any():
            raise ValueError("average reward needs a continuing problem without terminal states")
        self.tau, self.ref, self.tol, self.max_sweeps = tau, ref, tol, max_sweeps

    def _solve(self):
        h, spans = np.zeros(self.mdp.n_states), []
        for _ in range(self.max_sweeps):
            q = self.mdp.r + self.mdp.P @ h
            diff = q.max(1) - h
            spans.append(float(diff.max() - diff.min()))
            if spans[-1] < self.tol:
                break
            h = h + self.tau * diff
            h -= h[self.ref]
        gain = float((diff.max() + diff.min()) / 2)
        return Solution(h, q - gain, greedy_policy(q), len(spans), spans, {"gain": gain})
