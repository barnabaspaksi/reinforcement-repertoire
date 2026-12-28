"""Semi-gradient TD(lambda) with accumulating or replacing traces: the backward view.

Book:         S&B §12.2 (eqs. 12.5 to 12.7, box); replacing traces, §12.5 and eq. 12.11.
Rule:         z <- gamma lam z + grad v(S,w);  w <- w + alpha delta z, delta the one-step TD error.
Convergence:  On-policy with linear v and decreasing alpha: with probability one (Tsitsiklis & Van Roy, 1997), with
              VE <= (1 - gamma lam)/(1 - gamma) min VE.
Cost:         O(d) per step, twice TD(0), and independent of the horizon.
Pitfalls:     Accumulating traces diverge for alpha that is large relative to 1/(trace length), notably when
              states are revisited within an episode. Replacing traces (binary features only) are more robust.
              The equivalence to the forward view is only approximate online; true_online_td.py is exact.
Use when:     Long delays or non-Markov observations; nonlinear v, for which no exact online version exists.
Beyond S&B:   Sutton (1988); van Seijen et al. (2016) compare the trace types. Bertsekas (2019), Ch. 5, reads it as
              the proximal algorithm for the linear system v = T_pi v, with lam the penalty parameter.
"""

import numpy as np

from ...approach_utils.features import require_binary
from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("td_lambda", book="12.2", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "traces", "linear", "on-policy"))
class TDLambda(LinearPrediction):
    def __init__(self, *args, lam=0.8, trace="accumulating", **kwargs):
        super().__init__(*args, **kwargs)
        if trace not in ("accumulating", "replacing"):
            raise ValueError("trace must be 'accumulating' or 'replacing'")
        self.lam, self.replacing = lam, trace == "replacing"

    def _begin(self):
        self.z = np.zeros(self.features.n)

    def _update(self, x, a, r, x2, a2, done):
        self.z *= self.gamma * self.lam
        if self.replacing:
            require_binary(x)
            self.z[x != 0] = 1.0
        else:
            self.z += x
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.w += self.alpha * delta * self.z
