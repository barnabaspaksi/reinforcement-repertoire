"""Discounting-aware importance sampling for Monte Carlo prediction.

Book:         S&B §5.8, eqs. 5.9 and 5.10.
Rule:         Read gamma as a probability of continuing. The return is then a mixture of flat partial returns
              Gbar_{t:h} = R_{t+1} + ... + R_h, and Gbar_{t:h} needs the ratios up to h-1 only:
              (1-gamma) sum_{h=t+1}^{T-1} gamma^{h-t-1} rho_{t:h-1} Gbar_{t:h} + gamma^{T-t-1} rho_{t:T-1} Gbar_{t:T}.
              The weighted version divides by the same sum without the Gbar factors.
Convergence:  Ordinary: unbiased. Weighted: consistent. For gamma < 1 the variance is reduced, sharply so when
              gamma is small and episodes are long; for gamma = 1 both reduce to the estimators of §5.5.
Cost:         O(T^2) per episode, since every pair (t, h) contributes.
Pitfalls:     The quadratic cost limits it to moderate T. No bootstrapping, so truncated episodes are dropped.
Use when:     Off-policy evaluation with strong discounting relative to the episode length.
Beyond S&B:   Mahmood, van Hasselt & Sutton (2014). The view of gamma as termination probability returns in
              GVFs (§17.1) and in stochastic shortest path reductions (Bertsekas & Tsitsiklis, 1996, Ch. 2).
"""

import numpy as np

from ...approach_utils.online import EpisodicMixin, TabularPrediction
from ...core.registry import register


@register("discounting_aware_is", book="5.8", kind="prediction", needs=("discrete", "policy"),
          tags=("monte-carlo", "off-policy", "importance-sampling"))
class DiscountingAwareIS(EpisodicMixin, TabularPrediction):
    def __init__(self, *args, weighted=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.weighted = weighted
        self.num, self.den = self.V * 0.0, self.V * 0.0

    def _learn_episode(self, steps, s2, done):
        if not done:
            return
        r = np.array([k.r for k in steps])
        rho = np.array([k.rho for k in steps])
        for t, k in enumerate(steps):
            m = len(steps) - t
            mix = self.gamma ** np.arange(m)  # degree of termination at each horizon
            mix[:-1] *= 1.0 - self.gamma
            weight = mix * np.cumprod(rho[t:])
            self.num[k.s] += weight @ np.cumsum(r[t:])
            self.den[k.s] += weight.sum() if self.weighted else 1.0
            if self.den[k.s] > 0:
                self.V[k.s] = self.num[k.s] / self.den[k.s]
