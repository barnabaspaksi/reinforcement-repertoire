"""Per-decision importance sampling for Monte Carlo prediction.

Book:         S&B §5.9, eqs. 5.13 to 5.15.
Rule:         G~_t = rho_t (R_{t+1} + gamma G~_{t+1}): each reward is weighted only by the ratios of the
              actions that preceded it. V(s) is the plain average of G~_t.
Convergence:  Unbiased, as E[rho_k] = 1 for the later, irrelevant ratios. The variance is usually lower than for
              ordinary importance sampling, though this is not guaranteed in every MDP (Liu et al., 2020).
Cost:         O(1) per step after the episode ends.
Pitfalls:     Still exponential variance in the horizon. No consistent weighted (self-normalised) version of the
              same simplicity is known; S&B note that the proposed estimators are not consistent.
Use when:     Rewards arrive throughout the episode and unbiasedness is required.
Beyond S&B:   Precup, Sutton & Singh (2000). Subtracting a value estimate as control variate gives §7.4 and the
              doubly robust estimator.
"""

from ...approach_utils.online import EpisodicMixin, TabularPrediction
from ...core.registry import register


@register("per_decision_is", book="5.9", kind="prediction", needs=("discrete", "policy"),
          tags=("monte-carlo", "off-policy", "importance-sampling"))
class PerDecisionIS(EpisodicMixin, TabularPrediction):
    def __init__(self, *args, alpha="1/n", **kwargs):
        super().__init__(*args, alpha=alpha, **kwargs)

    def _learn_episode(self, steps, s2, done):
        G = 0.0 if done else self.V[s2]
        for k in reversed(steps):
            G = k.rho * (k.r + self.gamma * G)
            self.V[k.s] += self._alpha(k.s) * (G - self.V[k.s])
