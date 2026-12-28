"""n-step semi-gradient TD with linear function approximation.

Book:         S&B §9.4 (eqs. 9.15 and 9.16, box).
Rule:         w <- w + alpha [G_{t:t+n} - w'x_t] x_t, with G_{t:t+n} bootstrapping from w'x_{t+n}.
Convergence:  On-policy, to the fixed point of Pi T^n. The bound improves to VE <= min VE / (1 - gamma^n), so n
              moves from the TD(0) fixed point to the Monte Carlo minimum.
Cost:         O(n d) memory; O(d) per step plus O(n) scalar work.
Pitfalls:     Larger n means more variance and a smaller stable alpha; updates are n steps late.
Use when:     Coarse features, where the bias of one-step bootstrapping matters.
Beyond S&B:   Bertsekas (2019), Ch. 5, stresses the same trade-off for lambda: bias falls, noise rises.
"""

from ...approach_utils.online import LinearPrediction, NStepMixin
from ...core.registry import register


@register("nstep_semi_gradient_td", book="9.4", kind="prediction", needs=("features", "policy"),
          tags=("n-step", "linear", "on-policy"))
class NStepSemiGradientTD(NStepMixin, LinearPrediction):
    def __init__(self, *args, n=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n

    def _backup(self, window, x2, a2, done):
        G = self.w @ x2
        for k in reversed(window):
            G = k.r + self.gamma * G
        x = window[0].s
        self.w += self.alpha * (G - self.w @ x) * x
