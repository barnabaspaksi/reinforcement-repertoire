"""Differential Q-learning: off-policy average-reward control without reference states.

Book:         Extends S&B §10.3.
Rule:         delta = R - Rbar + max_a Q(S',a) - Q(S,A);  Q(S,A) += alpha delta;  Rbar += eta alpha delta.
Convergence:  With probability one Rbar -> optimal reward rate and Q -> a solution of the optimality equation, for
              any behaviour that keeps visiting all pairs in a communicating MDP with a unique solution up
              to a constant (Wan, Naik & Sutton, 2021). It is the first such result without a reference.
Cost:         O(A) per step.
Pitfalls:     The offset of Q is determined by the initial values and eta, so only differences carry meaning.
              Large eta makes Rbar noisy.
Use when:     Default for tabular continuing control.
Beyond S&B:   Updating Rbar by delta rather than by R - Rbar is what makes off-policy learning possible, since
              the plain average measures the behaviour policy. Compare rvi_q_learning.py (Abounadi, Bertsekas
              & Borkar, 2001).
"""

from ...approach_utils.online import TabularControl
from ...core.registry import register


@register("differential_q_learning", book="ext 10.3", kind="control", needs=("discrete",),
          tags=("td", "off-policy", "average-reward"))
class DifferentialQLearning(TabularControl):
    def __init__(self, *args, eta=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.eta, self.r_bar = eta, 0.0

    def _update(self, s, a, r, s2, a2, done):
        delta = r - self.r_bar + (0.0 if done else self.Q[s2].max()) - self.Q[s, a]
        alpha = self._alpha(s, a)
        self.Q[s, a] += alpha * delta
        self.r_bar += self.eta * alpha * delta
