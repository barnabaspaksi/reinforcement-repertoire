"""True online TD(lambda) with dutch traces.

Book:         S&B §12.5 (eq. 12.11 and box).
Rule:         z <- gamma lam z + (1 - alpha gamma lam z'x) x
              w <- w + alpha (delta + V - V_old) z - alpha (V - V_old) x,  V = w'x, V' = w'x', V_old <- V'.
Convergence:  Produces exactly the weights of the online lambda-return algorithm at every step, for linear v (van
              Seijen & Sutton, 2014). Same limit as TD(lambda) for decreasing alpha.
Cost:         O(d) per step, about 50 % more than TD(lambda).
Pitfalls:     The equivalence needs linear v, a scalar step size that is constant within the episode, and the
              on-policy case. For lam = 1 and large alpha it is stable where accumulating traces are not.
Use when:     Default for linear on-policy prediction with traces.
Beyond S&B:   van Seijen et al. (2016). An off-policy extension is true online GTD(lambda) (van Hasselt et al.,
              2014).
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("true_online_td", book="12.5", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "traces", "linear", "on-policy"))
class TrueOnlineTD(LinearPrediction):
    def __init__(self, *args, lam=0.8, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam = lam

    def _begin(self):
        self.z, self._v_old = np.zeros(self.features.n), 0.0

    def _update(self, x, a, r, x2, a2, done):
        v, v2 = self.w @ x, self.w @ x2
        delta = r + self.gamma * v2 - v
        self.z = self.gamma * self.lam * self.z + (1.0 - self.alpha * self.gamma * self.lam * self.z @ x) * x
        self.w += self.alpha * (delta + v - self._v_old) * self.z - self.alpha * (v - self._v_old) * x
        self._v_old = v2
