"""HTD(lambda): a hybrid of TD(lambda) and GTD(lambda).

Book:         S&B §12.11.
Rule:         z  <- rho (gamma lam z + x),  zb <- gamma lam zb + x
              w <- w + alpha delta z + alpha ((z - zb)'v) (x - gamma x')
              v <- v + beta delta z - beta (zb'v) (x - gamma x')
Convergence:  Off-policy for linear v under conditions similar to GTD(lambda) (White & White, 2016). When b = pi, z =
              zb and the algorithm is exactly TD(lambda).
Cost:         O(d) per step, four vectors.
Pitfalls:     Two step sizes. The advantage over GTD(lambda) shrinks as the data become more off-policy.
Use when:     Data are mostly on-policy: the speed of TD, with protection against divergence.
Beyond S&B:   Maei (2011); Hackman (2012); White & White (2016) recommend it as a robust choice.
"""

import numpy as np

from ...core.registry import register
from .gtd_lambda import GTDLambda


@register("htd_lambda", book="12.11", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "traces", "gradient", "linear", "off-policy"))
class HTDLambda(GTDLambda):
    def _begin(self):
        self.z, self.zb = np.zeros(self.features.n), np.zeros(self.features.n)

    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.z = self.rho * (self.gamma * self.lam * self.z + x)
        self.zb = self.gamma * self.lam * self.zb + x
        d = x - self.gamma * x2
        correction, tracked = (self.z - self.zb) @ self.v, self.zb @ self.v
        self.w += self.alpha * (delta * self.z + correction * d)
        self.v += self.beta * (delta * self.z - tracked * d)
