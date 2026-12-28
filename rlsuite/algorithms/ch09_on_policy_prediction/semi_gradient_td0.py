"""Semi-gradient TD(0) with linear function approximation.

Book:         S&B §9.3 (box) and §9.4 (eqs. 9.9 to 9.14).
Rule:         w <- w + alpha [R + gamma w'x' - w'x] x.
Convergence:  On-policy, to the TD fixed point w = A^-1 b with A = E[x (x - gamma x')'], b = E[R x], with
              probability one (Tsitsiklis & Van Roy, 1997). There VE <= min VE / (1-gamma). The key is that A
              is positive definite when states are weighted by the on-policy distribution.
Cost:         O(d) per step.
Pitfalls:     It is not a gradient method: the target depends on w and that term is ignored. Off-policy or
              with nonlinear v it can diverge (Ch. 11; Tsitsiklis & Van Roy, 1997, give a nonlinear example).
              The bound is loose, yet the bias can be real for gamma near 1.
Use when:     Default for linear on-policy prediction.
Beyond S&B:   The fixed point solves the projected Bellman equation v = Pi T v, with Pi T a contraction in the
              mu-weighted norm (Bertsekas, DPOC Vol. II, Ch. 6; Bertsekas & Tsitsiklis, 1996, Ch. 6). Finite-time
              rates: Bhandari et al. (2018).
"""

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("semi_gradient_td0", book="9.3", kind="prediction", needs=("features", "policy"),
          tags=("td", "linear", "on-policy"))
class SemiGradientTD0(LinearPrediction):
    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.w += self.alpha * delta * x
