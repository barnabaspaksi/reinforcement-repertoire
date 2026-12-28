"""Backward view of linear Monte Carlo with dutch traces.

Book:         S&B §12.6 (eqs. 12.13 and 12.14).
Rule:         During the episode: a <- a - alpha x (x'a), z <- z + (1 - alpha z'x) x. At the end, when the outcome G
              is known: w = a + alpha G z.
Convergence:  Exactly the result of gradient_mc.py applied to the same episode, hence the same properties.
Cost:         O(d) per step, spread evenly, and O(d) memory whatever the episode length.
Pitfalls:     As in S&B, the return must be the same for all time steps: gamma = 1 and a single reward at the
              end. For general rewards use true online TD(1).
Use when:     To see that traces are not tied to TD learning: they arise whenever long-delayed targets are to
              be learned with evenly distributed computation.
Beyond S&B:   van Hasselt & Sutton (2015) develop this independence of span.
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("dutch_trace_mc", book="12.6", kind="prediction", needs=("features", "policy"),
          tags=("monte-carlo", "traces", "linear", "on-policy"))
class DutchTraceMC(LinearPrediction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.gamma != 1.0:
            raise ValueError("this algorithm is defined for gamma = 1")

    def _begin(self):
        self._aux, self.z, self._reward = self.w.copy(), np.zeros(self.features.n), 0.0

    def _update(self, x, a, r, x2, a2, done):
        if self._reward != 0.0:
            raise ValueError("a reward before the final step: use true_online_td with lam=1 instead")
        self._aux -= self.alpha * x * (x @ self._aux)
        self.z += (1.0 - self.alpha * self.z @ x) * x
        self._reward, self._last = r, x2

    def _finish(self):
        outcome = self._reward + self.w @ self._last  # the last features are zero after termination
        self.w = self._aux + self.alpha * outcome * self.z
