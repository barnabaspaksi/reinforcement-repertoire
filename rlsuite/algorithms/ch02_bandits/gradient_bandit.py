"""Gradient bandit: stochastic gradient ascent on softmax preferences.

Book:         S&B §2.8, eqs. 2.11 and 2.12.
Rule:         H(a) <- H(a) + alpha (R - Rbar)(1{a=A} - pi(a)), pi = softmax(H), Rbar = running average reward.
Convergence:  The update is an unbiased sample of the exact gradient of E[R]; the baseline leaves the mean
              unchanged and only alters the variance. The objective is not concave in H, yet the exact
              gradient flow reaches the optimum at rate O(1/t) (Mei et al., 2020).
Cost:         O(k) per play.
Pitfalls:     The gradient vanishes near deterministic policies, so a large alpha can commit to a bad arm and
              then hardly recover. Without a baseline, performance depends on the offset of the rewards.
Use when:     Only relative preferences matter, or as the smallest instance of REINFORCE (Ch. 13).
Beyond S&B:   With importance-weighted rewards for every arm this becomes exponential weights, which is
              optimal against adversaries; see exp3.py. Williams (1992) introduced the estimator.
"""

import numpy as np

from ...approach_utils.bandits import BanditAgent
from ...approach_utils.policies import sample, softmax
from ...core.registry import register


@register("gradient_bandit", book="2.8", kind="bandit", tags=("policy-gradient",))
class GradientBandit(BanditAgent):
    def __init__(self, k, *, alpha=0.1, baseline=True, seed=None):
        super().__init__(k, seed=seed)
        self.alpha, self.baseline = alpha, baseline
        self.H, self.r_bar = np.zeros(k), 0.0

    def _choose(self, obs):
        return sample(softmax(self.H), self.rng)

    def _learn(self, obs, a, r):
        if self.baseline:  # includes the current reward, as in S&B
            self.r_bar += (r - self.r_bar) / self.t
        pi = softmax(self.H)
        self.H += self.alpha * (r - self.r_bar) * ((np.arange(self.k) == a) - pi)

    def act(self, obs):
        return int(np.argmax(self.H))
