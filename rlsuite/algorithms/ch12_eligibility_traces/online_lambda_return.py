"""Online lambda-return algorithm: redo all updates at every step.

Book:         S&B §12.4.
Rule:         At each time h, restart from the weights at the beginning of the episode and apply
              w <- w + alpha [G^lam_{t:h} - w'x_t] x_t for t = 0, ..., h-1, with the interim lambda-returns
              truncated at the current horizon h.
Convergence:  As the off-line lambda-return algorithm, but it uses the data at once, inside the episode.
Cost:         O(h d) at step h, hence O(T^2 d) per episode. Not meant for use, but as the ideal target.
Pitfalls:     Quadratic time; the episode must be stored.
Use when:     Checking implementations: true_online_td.py must give exactly the same weights in the linear case.
Beyond S&B:   van Seijen & Sutton (2014); van Seijen et al. (2016) prove the equivalence.
"""

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("online_lambda_return", book="12.4", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "forward-view", "linear", "on-policy"))
class OnlineLambdaReturn(LinearPrediction):
    def __init__(self, *args, lam=0.8, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam = lam

    def _begin(self):
        self._w0, self._v = self.w.copy(), None
        self._steps = []  # (x_t, w_{t-1}'x_t, delta'_t), as in truncated_td_lambda.py

    def _update(self, x, a, r, x2, a2, done):
        v = self.w @ x if self._v is None else self._v
        v2 = self.w @ x2
        self._steps.append((x, v, r + self.gamma * v2 - v))
        self._v = v2
        targets, total = [], 0.0
        for _, v, delta in reversed(self._steps):
            total = delta + self.gamma * self.lam * total
            targets.append(v + total)
        self.w = self._w0.copy()
        for (x, _, _), G in zip(self._steps, reversed(targets)):
            self.w += self.alpha * (G - self.w @ x) * x
