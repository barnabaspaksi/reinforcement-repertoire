"""TTD(lambda): the n-step truncated lambda-return algorithm.

Book:         S&B §12.3 (eqs. 12.9 and 12.10).
Rule:         w_{t+n} = w_{t+n-1} + alpha [G^lam_{t:t+n} - w_{t+n-1}'x_t] x_t, computed from
              G^lam_{t:t+n} = w_{t-1}'x_t + sum_{i=t}^{t+n-1} (gamma lam)^{i-t} delta'_i,
              delta'_i = R_{i+1} + gamma w_i'x_{i+1} - w_{i-1}'x_i.
Convergence:  As TD(lambda), with an error of order (gamma lam)^n from the truncation.
Cost:         O(n d) memory, O(d) per step and O(n) scalar work, or O(1) with a running sum.
Pitfalls:     Updates are delayed by n steps. n should cover the effective length 1/(1 - gamma lam).
Use when:     Batches or replay with neural networks, where eligibility traces are awkward: this is the form
              behind GAE and most lambda-return implementations in deep RL.
Beyond S&B:   Cichosz (1995); van Seijen (2016).
"""

from collections import deque

from ...approach_utils.online import LinearPrediction
from ...core.registry import register


@register("truncated_td_lambda", book="12.3", kind="prediction", needs=("features", "policy"),
          tags=("lambda", "n-step", "forward-view", "linear", "on-policy"))
class TruncatedTDLambda(LinearPrediction):
    def __init__(self, *args, lam=0.8, n=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.n = lam, n

    def _begin(self):
        self._window = deque()  # (x_t, w_{t-1}'x_t, delta'_t)
        self._v = None  # w_{t-1}'x_t for the current state

    def _update(self, x, a, r, x2, a2, done):
        v = self.w @ x if self._v is None else self._v
        v2 = self.w @ x2
        self._window.append((x, v, r + self.gamma * v2 - v))
        self._v = v2
        if len(self._window) == self.n:
            self._learn_oldest()

    def _learn_oldest(self):
        total = 0.0
        for _, _, delta in reversed(self._window):
            total = delta + self.gamma * self.lam * total
        x, v, _ = self._window.popleft()
        self.w += self.alpha * (v + total - self.w @ x) * x

    def _finish(self):
        while self._window:
            self._learn_oldest()
