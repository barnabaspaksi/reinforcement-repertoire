"""Emphatic n-step semi-gradient TD: interest and emphasis for on-policy learning.

Book:         S&B §9.11, eqs. 9.25 and 9.26.
Rule:         w <- w + alpha M_t [G_{t:t+n} - w'x_t] x_t, with M_t = I_t + gamma^n M_{t-n}.
              I_t >= 0 is the interest in valuing S_t accurately, M_t the resulting emphasis.
Convergence:  As n-step semi-gradient TD, but to a fixed point of VE weighted by the emphasis instead of mu.
              For Monte Carlo updates M_t = I_t, as nothing is bootstrapped from.
Cost:         As n-step TD plus n scalars.
Pitfalls:     States used as bootstrap targets inherit emphasis even if their own interest is zero; leaving that
              out biases the states of interest. The emphasis grows to 1/(1-gamma^n), and without
              bound in long episodes with gamma = 1, so alpha must shrink accordingly.
Use when:     Limited capacity should go to some states, for instance early states in long discounted episodes.
Beyond S&B:   Sutton, Mahmood & White (2016). The off-policy version with ratios restores stability, see
              ch11_off_policy_approximation/emphatic_td.py.
"""

from collections import deque

from ...approach_utils.online import LinearPrediction, NStepMixin
from ...core.registry import register


@register("interest_emphasis", book="9.11", kind="prediction", needs=("features", "policy"),
          tags=("n-step", "linear", "on-policy", "emphatic"))
class InterestEmphasisTD(NStepMixin, LinearPrediction):
    """`interest(obs)` returns I_t; the default is 1 for every state."""

    def __init__(self, *args, n=1, interest=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.n, self.interest = n, interest or (lambda obs: 1.0)

    def _begin(self):
        super()._begin()
        self._I = deque()  # interests of the states in the window
        self._M = deque([0.0] * self.n, maxlen=self.n)  # M_{t-n}, ..., M_{t-1}

    def _select(self, x, obs):
        self._I.append(float(self.interest(obs)))
        return super()._select(x, obs)

    def _backup(self, window, x2, a2, done):
        G = self.w @ x2
        for k in reversed(window):
            G = k.r + self.gamma * G
        M = self._I.popleft() + self.gamma**self.n * self._M[0]
        self._M.append(M)
        x = window[0].s
        self.w += self.alpha * M * (G - self.w @ x) * x
