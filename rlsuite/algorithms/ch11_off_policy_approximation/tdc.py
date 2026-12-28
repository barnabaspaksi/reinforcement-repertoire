"""TDC: TD(0) with gradient correction, also known as GTD(0).

Book:         S&B §11.7 (end of the section).
Rule:         w_{t+1} = w_t + alpha rho_t [delta_t x_t - gamma (x_t . v_t) x_{t+1}],
              v_{t+1} = v_t + beta rho_t (delta_t - v_t . x_t) x_t.
Convergence:  As GTD2: to the minimum of the projected Bellman error with two time scales (Sutton et al., 2009;
              Maei, 2011).
Cost:         O(d) per step, two weight vectors.
Pitfalls:     If beta is too small the correction is missing and it behaves like unstable TD; on Baird's
              counterexample progress is very slow, with VE staying large though PBE vanishes (S&B Figure 11.5).
              High variance through rho remains.
Use when:     First choice among gradient-TD methods; near on-policy it is almost as fast as TD.
Beyond S&B:   TDRC (Ghiassian et al., 2020) regularises v and removes the second step size in practice
              (`ridge` > 0 with beta = alpha gives it). Nonlinear v: Maei et al. (2009). With traces: GTD(lambda).
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("tdc", book="11.7", kind="prediction", needs=("features", "policy"),
          tags=("gradient", "linear", "off-policy"))
class TDC(LinearPrediction):
    def __init__(self, *args, beta=0.05, ridge=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta, self.ridge, self.v = beta, ridge, np.zeros(self.features.n)

    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        vx = self.v @ x
        self.w += self.alpha * self.rho * (delta * x - self.gamma * vx * x2)
        self.v += self.beta * (self.rho * (delta - vx) * x - self.ridge * self.v)
