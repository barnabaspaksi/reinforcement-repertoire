"""Off-policy Monte Carlo prediction by ordinary or weighted importance sampling.

Book:         S&B §5.5 (eqs. 5.5 and 5.6) and §5.6 (incremental form, eqs. 5.7 and 5.8).
Rule:         W = prod_{k=t}^{T-1} pi(A_k|S_k)/b(A_k|S_k).
              ordinary: V(s) = sum W G / n.      weighted: V(s) = sum W G / sum W.
Convergence:  Ordinary is unbiased, but its variance is infinite as soon as E[W^2 G^2] is (S&B Example 5.5), and
              then the averages never settle. Weighted is biased, of order 1/n, and consistent; its variance
              vanishes even if the ratios have infinite variance, provided returns are bounded.
Cost:         O(1) per step after the episode ends.
Pitfalls:     Coverage is required: pi(a|s) > 0 implies b(a|s) > 0. The variance of W grows exponentially with
              the horizon, so few long episodes carry any information. Watch the effective sample size.
Use when:     Evaluating a policy from logged data over short horizons. Prefer weighted in practice.
Beyond S&B:   Precup, Sutton & Singh (2000). Doubly robust estimators (Jiang & Li, 2016) add a value model as
              control variate; see ch07_nstep/nstep_control_variates.py for the online analogue. Marginalised
              ratios of state distributions avoid the exponential growth (Liu et al., 2018).
"""

from ...approach_utils.online import EpisodicMixin, TabularPrediction
from ...core.registry import register


@register("mc_off_policy_prediction", book="5.5", kind="prediction", needs=("discrete", "policy"),
          tags=("monte-carlo", "off-policy", "importance-sampling"))
class MCOffPolicyPrediction(EpisodicMixin, TabularPrediction):
    """Every-visit form. `C[s]` is the cumulative weight, `N[s]` the number of visits."""

    def __init__(self, *args, weighted=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.weighted = weighted
        self.C = self.V * 0.0

    def _learn_episode(self, steps, s2, done):
        G, W = 0.0 if done else self.V[s2], 1.0
        for k in reversed(steps):
            G = k.r + self.gamma * G
            W *= k.rho
            if self.weighted:
                if W == 0.0:
                    break  # earlier weights are zero as well and would change nothing
                self.C[k.s] += W
                self.V[k.s] += W / self.C[k.s] * (G - self.V[k.s])
            else:  # zero-weight episodes still count in the denominator
                self.N[k.s] += 1
                self.V[k.s] += (W * G - self.V[k.s]) / self.N[k.s]
