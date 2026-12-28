"""n-step TD prediction, on-policy or with importance sampling.

Book:         S&B §7.1 (eqs. 7.1 and 7.2, box) and §7.3 (eq. 7.9).
Rule:         G_{t:t+n} = R_{t+1} + ... + gamma^{n-1} R_{t+n} + gamma^n V(S_{t+n}),
              V(S_t) <- V(S_t) + alpha rho_{t:t+n-1} [G_{t:t+n} - V(S_t)].
Convergence:  Error reduction property (eq. 7.3): the worst error of the expected n-step return is at most
              gamma^n times that of V. Hence convergence for every n under the usual conditions.
Cost:         O(1) amortised here by a window of n transitions (O(n) per backup); updates are n steps late.
Pitfalls:     n trades bias (small n) against variance (large n). The best n depends on alpha and the task, and
              intermediate values usually win. Off-policy, rho is a product of n ratios.
Use when:     Rewards are delayed by a roughly known number of steps, or as a simple substitute for traces.
Beyond S&B:   Averaging over n with weights (1-lambda) lambda^{n-1} gives TD(lambda) (Ch. 12), which avoids
              choosing one n and spreads the computation evenly. Watkins (1989) introduced n-step returns.
"""

import math

from ...approach_utils.online import NStepMixin, TabularPrediction
from ...core.registry import register


@register("nstep_td", book="7.1", kind="prediction", needs=("discrete", "policy"),
          tags=("n-step", "on-policy", "off-policy"))
class NStepTD(NStepMixin, TabularPrediction):
    def __init__(self, *args, n=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n

    def _backup(self, window, s2, a2, done):
        G = 0.0 if done else self.V[s2]
        for k in reversed(window):
            G = k.r + self.gamma * G
        rho = math.prod(k.rho for k in window)
        s = window[0].s
        self.V[s] += self._alpha(s) * rho * (G - self.V[s])
