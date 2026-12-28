"""True online Sarsa(lambda) with dutch traces.

Book:         S&B §12.7 (last box).
Rule:         True online TD(lambda) applied to state-action features: with Q = q(S,A), Q' = q(S',A'),
              z <- gamma lam z + (1 - alpha gamma lam z'x) x,
              w <- w + alpha (delta + Q - Q_old) z - alpha (Q - Q_old) x.
Convergence:  Equals the online lambda-return algorithm for action values exactly; for control the caveats of
              semi-gradient Sarsa remain.
Cost:         O(A d) per step.
Pitfalls:     Linear q only. alpha must be a scalar, constant within an episode.
Use when:     Default for linear on-policy control. In the comparisons of van Seijen et al. (2016) it is as good
              as or better than Sarsa(lambda) with either classical trace, without a choice of trace type.
Beyond S&B:   van Seijen et al. (2016) also cover linear features with overlapping, non-binary values, where
              replacing traces are not defined.
"""

import numpy as np

from ...approach_utils.online import LinearControl
from ...core.registry import register


@register("true_online_sarsa", book="12.7", kind="control", needs=("features",),
          tags=("lambda", "traces", "linear", "on-policy"))
class TrueOnlineSarsa(LinearControl):
    next_action_first = True

    def __init__(self, *args, lam=0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam = lam

    def _begin(self):
        self.Z, self._q_old = np.zeros_like(self.W), 0.0

    def _update(self, x, a, r, x2, a2, done):
        q, q2 = self.W[a] @ x, self.W[a2] @ x2
        delta = r + self.gamma * q2 - q
        overlap = self.Z[a] @ x
        self.Z *= self.gamma * self.lam
        self.Z[a] += (1.0 - self.alpha * self.gamma * self.lam * overlap) * x
        self.W += self.alpha * (delta + q - self._q_old) * self.Z
        self.W[a] -= self.alpha * (q - self._q_old) * x
        self._q_old = q2
