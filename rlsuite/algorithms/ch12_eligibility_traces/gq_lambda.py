"""GQ(lambda): gradient TD with traces for action values and control.

Book:         S&B §12.11.
Rule:         xbar' = sum_a pi(a|S') x(S',a);  delta = R + gamma w'xbar' - w'x;  z <- gamma lam rho z + x
              w <- w + alpha delta z - alpha gamma (1-lam) (z'v) xbar'
              v <- v + beta delta z - beta (v'x) x
Convergence:  For a fixed target policy: to the minimum of the projected Bellman error (Maei & Sutton, 2010). With a
              greedy target (Greedy-GQ, Maei et al., 2010) to a local optimum of a nonconvex objective.
Cost:         O(A d) per step.
Pitfalls:     As GTD(lambda). In control it is usually slower than semi-gradient Q-learning whenever the latter is
              stable.
Use when:     Off-policy control with linear features where divergence is a real risk.
Beyond S&B:   Ghiassian et al. (2020) add regularised corrections (QRC), which make it competitive with networks.
"""

import numpy as np

from ...approach_utils.online import LinearControl
from ...core.registry import register


@register("gq_lambda", book="12.11", kind="control", needs=("features",),
          tags=("lambda", "traces", "gradient", "linear", "off-policy"))
class GQLambda(LinearControl):
    def __init__(self, *args, lam=0.4, beta=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.beta, self.V2 = lam, beta, np.zeros_like(self.W)

    def _begin(self):
        self.Z = np.zeros_like(self.W)

    def _update(self, x, a, r, x2, a2, done):
        Xbar = np.outer(self.target(x2), x2)
        delta = r + self.gamma * np.sum(self.W * Xbar) - self.W[a] @ x
        self.Z *= self.gamma * self.lam * self.target(x)[a] / self.p
        self.Z[a] += x
        zv, vx = np.sum(self.Z * self.V2), self.V2[a] @ x
        self.W += self.alpha * (delta * self.Z - self.gamma * (1 - self.lam) * zv * Xbar)
        self.V2 += self.beta * delta * self.Z
        self.V2[a] -= self.beta * vx * x
