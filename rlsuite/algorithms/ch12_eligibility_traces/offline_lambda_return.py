"""Off-line lambda-return algorithm: the forward view.

Book:         S&B §12.1 (eqs. 12.2 to 12.4).
Rule:         At the end of the episode, for each t: w <- w + alpha [G^lam_t - w'x_t] x_t, with
              G^lam_t = R_{t+1} + gamma [(1-lam) w'x_{t+1} + lam G^lam_{t+1}].
Convergence:  On-policy, to a point with VE <= (1 - gamma lam)/(1 - gamma) min VE (Tsitsiklis & Van Roy, 1997).
              lam = 1 is gradient Monte Carlo.
Cost:         O(d) per step with the backward recursion, but the whole episode must be stored.
Pitfalls:     No learning during the episode; not applicable to continuing tasks.
Use when:     As the reference that the backward-view algorithms approximate, or for short episodes.
Beyond S&B:   G^lam is the sampled operator T^(lambda) of Bertsekas & Tsitsiklis (1996), Ch. 5, a contraction with
              modulus gamma(1-lam)/(1-gamma lam). GAE (Schulman et al., 2016) is the same sum for advantages.
"""

from ...approach_utils.online import EpisodicMixin, LinearPrediction
from ...core.registry import register


@register("offline_lambda_return", book="12.1", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "forward-view", "linear", "on-policy"))
class OfflineLambdaReturn(EpisodicMixin, LinearPrediction):
    def __init__(self, *args, lam=0.8, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam = lam

    def _learn_episode(self, steps, x2, done):
        G = v_next = self.w @ x2
        targets = []
        for k in reversed(steps):
            G = k.r + self.gamma * ((1 - self.lam) * v_next + self.lam * G)
            v_next = self.w @ k.s
            targets.append(G)
        for k, G in zip(steps, reversed(targets)):
            self.w += self.alpha * (G - self.w @ k.s) * k.s
