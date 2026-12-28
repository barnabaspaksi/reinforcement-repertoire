"""Naive residual gradient: gradient descent on the mean squared TD error.

Book:         S&B §11.5 (first part; eq. 11.23 and Examples 11.2 and 11.3).
Rule:         w <- w + alpha rho delta [grad v(S) - gamma grad v(S')].
Convergence:  True SGD on TDE(w) = E[delta^2], so robust, for nonlinear v and off-policy data as well.
Cost:         O(d) per step.
Pitfalls:     The objective is wrong. With stochastic transitions E[delta^2] = BE + variance of the target, and
              the second term pushes towards temporal smoothing: values of states with the same successor are
              pulled together even with a full table (A-split example). It is usually slow as well.
Use when:     Deterministic transitions, where TDE equals the Bellman error; as a regulariser otherwise.
Beyond S&B:   Baird (1995) mixes it with the semi-gradient (residual algorithms) for speed plus stability.
              Bellman residual minimisation in batch form: adp/bellman_residual_minimization.py.
"""

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("naive_residual_gradient", book="11.5", kind="prediction", needs=("features", "policy"),
          tags=("gradient", "linear", "off-policy"))
class NaiveResidualGradient(LinearPrediction):
    def _update(self, x, a, r, x2, a2, done):
        delta = r + self.gamma * self.w @ x2 - self.w @ x
        self.w += self.alpha * self.rho * delta * (x - self.gamma * x2)
