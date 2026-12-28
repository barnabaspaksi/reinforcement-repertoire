"""Gradient Monte Carlo prediction.

Book:         S&B §9.3 (box); state aggregation, its simplest instance, is Example 9.1.
Rule:         w <- w + alpha [G_t - v(S_t, w)] grad v(S_t, w), with v = w'x here.
Convergence:  True stochastic gradient descent on VE(w) = sum_s mu(s) [v_pi(s) - v(s,w)]^2. For linear v it
              reaches the global minimum of VE under Robbins-Monro steps.
Cost:         O(d) per step, after the episode ends.
Pitfalls:     High variance of G forces small alpha. Conditioning of the features governs the speed. Every state
              visit updates w, so states are weighted by the on-policy distribution mu, not uniformly.
Use when:     The minimum of VE itself is wanted, or bootstrapping is suspect because of aliasing.
Beyond S&B:   TD's fixed point can be worse by a factor up to 1/(1-gamma) (eq. 9.14) but is reached faster; see
              semi_gradient_td0.py. Bertsekas (2019), Ch. 3, treats the batch, least-squares counterpart.
"""

from ...approach_utils.online import EpisodicMixin, LinearPrediction
from ...core.registry import register


@register("gradient_mc", book="9.3", kind="prediction", needs=("features", "policy"),
          tags=("monte-carlo", "linear", "on-policy"))
class GradientMC(EpisodicMixin, LinearPrediction):
    def _learn_episode(self, steps, x2, done):
        G = self.w @ x2  # x2 is zero after termination
        returns = []
        for k in reversed(steps):
            G = k.r + self.gamma * G
            returns.append(G)
        for k, G in zip(steps, reversed(returns)):
            self.w += self.alpha * (G - self.w @ k.s) * k.s
