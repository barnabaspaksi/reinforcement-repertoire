"""Off-policy TD(lambda) with per-decision importance sampling and control variates.

Book:         S&B §12.8 and §12.9 (eqs. 12.22 to 12.25).
Rule:         z <- rho (gamma lam z + grad v(S,w));  w <- w + alpha delta z, delta the one-step TD error.
Convergence:  In the tabular case for the expected updates, given coverage and small enough lam or bounded traces.
              With function approximation it is a semi-gradient method and can diverge like off-policy TD(0).
Cost:         O(d) per step.
Pitfalls:     The trace is a product of ratios; its variance is infinite when E[rho^2] (gamma lam)^2 >= 1. Reduce lam
              when pi and b differ, or cap rho.
Use when:     Tabular or mildly off-policy prediction. Otherwise gtd_lambda.py, htd_lambda.py or
              emphatic_td_lambda.py.
Beyond S&B:   Precup, Sutton & Singh (2000). V-trace (Espeholt et al., 2018) caps the ratios: the cap in the trace
              controls speed, the cap in delta changes the policy whose value is learned. `trace_cap` caps the
              former only, which leaves the fixed point unchanged in the tabular case.
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("off_policy_td_lambda", book="12.9", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "traces", "linear", "off-policy", "control-variate"))
class OffPolicyTDLambda(LinearPrediction):
    def __init__(self, *args, lam=0.8, trace_cap=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.trace_cap = lam, np.inf if trace_cap is None else trace_cap

    def _begin(self):
        self.e = np.zeros(self.features.n)  # trace before the correction for the current action

    def _update(self, x, a, r, x2, a2, done):
        self.e += x
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.w += self.alpha * self.rho * delta * self.e
        self.e *= self.gamma * self.lam * min(self.rho, self.trace_cap)
