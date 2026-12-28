"""Exp3: exponential weights for adversarial bandits.

Book:         Extends S&B §2.8; the softmax form is that of the gradient bandit, the estimator is not.
Rule:         p = softmax(eta * L), estimate every arm by Lhat(a) = 1{a=A}(r - 1)/p(A), then L <- L + Lhat.
              Working with losses 1 - r keeps the estimates bounded above, which controls the variance.
Convergence:  With eta = sqrt(2 ln k / (T k)), the pseudo-regret is at most sqrt(2 T k ln k) for every reward
              sequence in [0, 1], with no stochastic assumption (Auer et al., 2002b; Lattimore & Szepesvari,
              2020, Ch. 11).
Cost:         O(k) per play.
Pitfalls:     Regret is measured against the best fixed arm, a weak target when the best arm changes; Exp3.S
              handles switches. On stochastic problems it is much worse than UCB. The realised regret has
              high variance; Exp3-IX (Neu, 2015) fixes that.
Use when:     Rewards are chosen by an opponent or drift arbitrarily, e.g. self-play or algorithm selection.
Beyond S&B:   Exponential weights is mirror descent with the entropy; the same geometry gives the natural
              policy gradient in tabular MDPs (Agarwal et al., 2021), see ch13_policy_gradient.
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.policies import sample, softmax
from ...core.registry import register


@register("exp3_bandit", book="ext 2.8", kind="bandit", tags=("adversarial", "regret"))
class Exp3(BanditAgent):
    def __init__(self, k, *, eta=None, horizon=1000, seed=None):
        super().__init__(k, seed=seed)
        self.eta = eta if eta is not None else np.sqrt(2 * np.log(k) / (horizon * k))
        self.L = np.zeros(k)

    def _choose(self, obs):
        self.p = softmax(self.eta * self.L)
        return sample(self.p, self.rng)

    def _learn(self, obs, a, r):
        if not 0.0 <= r <= 1.0:
            raise ValueError("Exp3 needs rewards in [0, 1]")
        self.L[a] += (r - 1.0) / self.p[a]

    def act(self, obs):
        return int(np.argmax(self.L))
