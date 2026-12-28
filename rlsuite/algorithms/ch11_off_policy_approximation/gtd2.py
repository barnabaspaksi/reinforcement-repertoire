"""GTD2: gradient TD learning on the projected Bellman error.

Book:         S&B §11.7 (eqs. 11.27 to 11.29).
Rule:         v_{t+1} = v_t + beta rho_t (delta_t - v_t . x_t) x_t             (fast)
              w_{t+1} = w_t + alpha rho_t (x_t - gamma x_{t+1}) (x_t . v_t)    (slow)
              v tracks the least-squares solution E[x x']^-1 E[rho delta x].
Convergence:  With probability one to the minimum of the projected Bellman error for linear v, on- or
              off-policy, if alpha/beta -> 0 suitably (Sutton et al., 2009).
Cost:         O(d) per step, two weight vectors.
Pitfalls:     Often much slower than TD when TD is stable, because it depends on squared conditioning. The second
              step size needs tuning; beta should exceed alpha. Zero PBE is still not zero VE (§11.4).
Use when:     Off-policy evaluation with linear features where divergence would be unacceptable.
Beyond S&B:   Liu et al. (2015) show it is a primal-dual method for a saddle-point problem, which gives
              finite-sample bounds and accelerated versions. In practice TDC is usually faster.
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("gtd2", book="11.7", kind="prediction", needs=("features", "policy"),
          tags=("gradient", "linear", "off-policy"))
class GTD2(LinearPrediction):
    def __init__(self, *args, beta=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta, self.v = beta, np.zeros(self.features.n)

    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        vx = self.v @ x
        self.w += self.alpha * self.rho * (x - self.gamma * x2) * vx
        self.v += self.beta * self.rho * (delta - vx) * x
