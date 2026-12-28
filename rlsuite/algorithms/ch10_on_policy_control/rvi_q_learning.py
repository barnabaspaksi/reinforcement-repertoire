"""RVI Q-learning: stochastic relative value iteration for average reward.

Book:         Extends S&B §10.3; the exact algorithm is in adp/relative_value_iteration.py.
Rule:         Q(S,A) <- Q(S,A) + alpha [R + max_a Q(S',a) - f(Q) - Q(S,A)], with f(Q) = Q(s0,a0) for a reference
              pair, or f(Q) = mean of Q. f(Q) converges to the optimal reward rate.
Convergence:  With probability one for unichain MDPs (all stationary policies) with a state recurrent under all
              of them, and suitable decreasing steps (Abounadi, Bertsekas & Borkar, 2001), by the ODE method.
Cost:         O(A) per step; O(S A) if f is the mean over the table.
Pitfalls:     The reference pair must be visited often, otherwise the offset, and with it every value, lags.
Use when:     Average-reward control with an obvious regeneration state such as an empty queue.
Beyond S&B:   Bertsekas, DPOC Vol. II, Ch. 5, also gives the stochastic shortest path variant, which measures
              rewards between visits to a recurrent state.
"""

import numpy as np

from ...approach_utils.online import TabularControl
from ...core.registry import register


@register("rvi_q_learning", book="ext 10.3", kind="control", needs=("discrete",),
          tags=("td", "off-policy", "average-reward", "bertsekas"))
class RVIQLearning(TabularControl):
    def __init__(self, *args, reference=(0, 0), **kwargs):
        """`reference` is a pair (s0, a0) or "mean"."""
        super().__init__(*args, **kwargs)
        self.reference = reference

    @property
    def r_bar(self) -> float:
        return float(np.mean(self.Q) if self.reference == "mean" else self.Q[self.reference])

    def _update(self, s, a, r, s2, a2, done):
        nxt = 0.0 if done else self.Q[s2].max()
        self.Q[s, a] += self._alpha(s, a) * (r + nxt - self.r_bar - self.Q[s, a])
