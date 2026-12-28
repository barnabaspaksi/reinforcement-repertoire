"""R-learning: tabular off-policy control for average reward.

Book:         Extends S&B §10.3; it appeared in the first edition (§6.7) and was replaced in the second.
Rule:         delta = R - rho + max_a Q(S',a) - Q(S,A);  Q(S,A) += alpha delta;  if A was greedy in S:
              rho += beta [R - rho + max_a Q(S',a) - max_a Q(S,a)].
Convergence:  No proof is known for this form. Differential Q-learning and RVI Q-learning have one.
Cost:         O(A) per step.
Pitfalls:     Sensitive to exploration and to beta (Mahadevan, 1996). Because rho moves only on greedy steps,
              its estimate depends on how often ties and explorations occur.
Use when:     Mainly as a historical reference; prefer differential_q_learning.py.
Beyond S&B:   Schwartz (1993); Singh (1994) for variants.
"""

from ...approach_utils.online import TabularControl
from ...core.registry import register


@register("r_learning", book="ext 10.3", kind="control", needs=("discrete",),
          tags=("td", "off-policy", "average-reward"))
class RLearning(TabularControl):
    def __init__(self, *args, beta=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta, self.r_bar = beta, 0.0

    def _update(self, s, a, r, s2, a2, done):
        nxt = 0.0 if done else self.Q[s2].max()
        greedy = self.Q[s, a] == self.Q[s].max()
        self.Q[s, a] += self._alpha(s, a) * (r - self.r_bar + nxt - self.Q[s, a])
        if greedy:
            nxt = 0.0 if done else self.Q[s2].max()
            self.r_bar += self.beta * (r - self.r_bar + nxt - self.Q[s].max())
