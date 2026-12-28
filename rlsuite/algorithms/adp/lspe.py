"""LSPE(lambda): least-squares policy evaluation.

Book:         Extends S&B §9.8. Source: Bertsekas & Ioffe (1996); Nedic & Bertsekas (2003).
Rule:         With A = sum z (x - gamma x')', b = sum R z, B = sum x x' (+ eps I):
              w <- w + step B^-1 (b - A w), after each transition.
Convergence:  It is projected value iteration, w <- argmin ||Xw - T^(lam) X w_old||, plus simulation noise that
              vanishes. As Pi T^(lam) is a contraction in the mu-norm, step = 1 converges on-policy, to the same
              limit as LSTD and at the same asymptotic rate (Yu & Bertsekas, 2009).
Cost:         O(d^2) per step.
Pitfalls:     Off-policy, Pi T need not contract and the iteration can diverge, whereas LSTD only solves a system.
Use when:     A good initial w is at hand, as in optimistic policy iteration: LSPE starts from it, LSTD ignores it.
Beyond S&B:   Bertsekas (2011) surveys LSTD, LSPE and TD as scaled versions of one iteration,
              w <- w - step D (A w - b), where D = B^-1 gives LSPE and D = I gives TD.
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("lspe", book="ext 9.8", kind="prediction", needs=("features", "policy"),
          tags=("bertsekas", "least-squares", "linear", "on-policy", "lambda"))
class LSPE(LinearPrediction):
    def __init__(self, *args, lam=0.0, step=1.0, eps=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        d = self.features.n
        self.lam, self.step_size = lam, step
        self.A, self.b, self.B_inv = np.zeros((d, d)), np.zeros(d), np.eye(d) / eps

    def _begin(self):
        self.z = np.zeros(self.features.n)

    def _update(self, x, a, r, x2, a2, done):
        self.z = self.gamma * self.lam * self.z + x
        self.A += np.outer(self.z, x - self.gamma * x2)
        self.b += r * self.z
        Bx = self.B_inv @ x
        self.B_inv -= np.outer(Bx, Bx) / (1.0 + x @ Bx)
        self.w += self.step_size * self.B_inv @ (self.b - self.A @ self.w)
