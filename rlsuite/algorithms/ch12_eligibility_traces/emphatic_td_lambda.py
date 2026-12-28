"""Emphatic TD(lambda).

Book:         S&B §12.11.
Rule:         F <- rho_prev gamma F + I,  M = lam I + (1-lam) F,  z <- rho (gamma lam z + M x),
              w <- w + alpha delta z.
Convergence:  Off-policy for linear v, with probability one (Yu, 2015), for general state-dependent lam and gamma.
              On-policy it is a differently weighted TD(lambda) that is stable for state-dependent
              discounting, where TD(lambda) may diverge.
Cost:         O(d) per step.
Pitfalls:     The followon trace F can have infinite variance; keep alpha very small or lam close to one, which
              shifts weight from F to the interest I.
Use when:     Off-policy evaluation with a single set of weights and moderate ratios.
Beyond S&B:   Sutton, Mahmood & White (2016). Emphatic weightings also appear in the correct off-policy policy
              gradient (Imani et al., 2018).
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("emphatic_td_lambda", book="12.11", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "traces", "emphatic", "linear", "off-policy"))
class EmphaticTDLambda(LinearPrediction):
    def __init__(self, *args, lam=0.8, interest=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.interest = lam, interest or (lambda obs: 1.0)

    def _begin(self):
        self.z, self.F, self._rho_prev = np.zeros(self.features.n), 0.0, 1.0

    def _select(self, x, obs):
        self._I = float(self.interest(obs))
        return super()._select(x, obs)

    def _update(self, x, a, r, x2, a2, done):
        self.F = self._rho_prev * self.gamma * self.F + self._I
        M = self.lam * self._I + (1 - self.lam) * self.F
        self.z = self.rho * (self.gamma * self.lam * self.z + M * x)
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.w += self.alpha * delta * self.z
        self._rho_prev = self.rho
