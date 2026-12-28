"""GTD(lambda): gradient TD with traces for state values.

Book:         S&B §12.11.
Rule:         z <- rho (gamma lam z + x)
              w <- w + alpha delta z - alpha gamma (1-lam) (z'v) x'
              v <- v + beta delta z - beta (v'x) x
              For lam = 0 this is TDC, except that TDC also multiplies the last term by rho.
Convergence:  Off-policy, for linear v, to the minimum of the projected Bellman error of T^(lambda), with two time
              scales (Maei, 2011).
Cost:         O(d) per step, three vectors.
Pitfalls:     Two step sizes, slow secondary weights, and the variance of the trace products. For lam = 1 the
              correction vanishes and only the variance is left.
Use when:     Stable off-policy evaluation with traces; the standard learner of a Horde (ch17_frontiers/gvf.py).
Beyond S&B:   Yu (2017) gives convergence results for constrained and unconstrained variants.
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("gtd_lambda", book="12.11", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "traces", "gradient", "linear", "off-policy"))
class GTDLambda(LinearPrediction):
    def __init__(self, *args, lam=0.8, beta=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.beta, self.v = lam, beta, np.zeros(self.features.n)

    def _begin(self):
        self.z = np.zeros(self.features.n)

    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.z = self.rho * (self.gamma * self.lam * self.z + x)
        zv = self.z @ self.v
        self.w += self.alpha * (delta * self.z - self.gamma * (1 - self.lam) * zv * x2)
        self.v += self.beta * (delta * self.z - (self.v @ x) * x)
