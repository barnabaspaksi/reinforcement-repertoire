"""Least-squares TD: LSTD(lambda).

Book:         S&B §9.8 (eqs. 9.20 to 9.22, box); lambda > 0 uses the traces of §12.2.
Rule:         A += z (x - gamma x')', b += R z, z = gamma lam z + x, w = A^-1 b. The inverse is kept directly
              with the Sherman-Morrison formula, starting from A^-1 = I / eps.
Convergence:  To the TD(lambda) fixed point, with the statistical rate of the best step sizes and without any
              step size (Bradtke & Barto, 1996; Boyan, 2002; Nedic & Bertsekas, 2003).
Cost:         O(d^2) time and memory per step, against O(d) for TD. In return it is far more data efficient.
Pitfalls:     It never forgets, which harms control, where the policy changes; `forgetting` < 1 discounts old data.
              eps matters early: too small gives wild estimates, too large slow ones. A can be near singular,
              and off-policy it need not be positive definite.
Use when:     d up to a few thousand, data expensive, policy fixed. The workhorse inside LSPI (adp/lspi.py).
Beyond S&B:   LSPE (Bertsekas & Ioffe, 1996) iterates towards the same point and tolerates singular A better;
              see adp/lspe.py. Regularised versions: Kolter & Ng (2009).
"""

import numpy as np

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("lstd", book="9.8", kind="prediction", needs=("features", "policy"),
          tags=("least-squares", "linear", "on-policy"))
class LSTD(LinearPrediction):
    def __init__(self, *args, lam=0.0, eps=1.0, forgetting=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.forgetting = lam, forgetting
        self.A_inv = np.eye(self.features.n) / eps
        self.b = np.zeros(self.features.n)

    def _begin(self):
        self.z = np.zeros(self.features.n)

    def _update(self, x, a, r, x2, a2, done):
        self.z = self.gamma * self.lam * self.z + x
        if self.forgetting < 1.0:
            self.A_inv /= self.forgetting
            self.b *= self.forgetting
        d = x - self.gamma * x2
        Az = self.A_inv @ self.z
        self.A_inv -= np.outer(Az, d @ self.A_inv) / (1.0 + d @ Az)
        self.b += r * self.z

    def _finish(self):
        self.w = self.A_inv @ self.b

    def value(self, obs):
        self.w = self.A_inv @ self.b
        return super().value(obs)
