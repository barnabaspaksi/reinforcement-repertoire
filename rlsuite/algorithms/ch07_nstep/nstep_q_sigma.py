"""n-step Q(sigma): a continuum between sampling and expectation.

Book:         S&B §7.6 (eq. 7.17 and box).
Rule:         G_{t:h} = R_{t+1} + gamma [sigma rho + (1-sigma) pi(A'|S')] (G_{t+1:h} - Q(S',A')) + gamma Vbar(S').
              sigma = 1 is Sarsa with importance sampling and control variate, sigma = 0 is tree backup. Pass a
              number or a function sigma(s, a).
Convergence:  Unbiased target for every sigma, hence the conditions of its two ends. De Asis et al. (2018)
              prove a contraction for the one-step case and find intermediate or decaying sigma fastest.
Cost:         O(n A) per backup.
Pitfalls:     One more parameter that interacts with n and alpha. In the off-policy case sigma > 0 brings the
              variance of importance ratios back in.
Use when:     Tuning is affordable, or to study the bias-variance trade-off with one implementation.
Beyond S&B:   The unifying operator R = Q + sum prod(gamma c_i) delta of Munos et al. (2016) covers Q(sigma), tree
              backup, Retrace and importance sampling through the choice of the trace coefficients c.
"""

from ...approach_utils.online import NStepMixin, TabularControl
from ...core.registry import register


@register("nstep_q_sigma", book="7.6", kind="control", needs=("discrete",),
          tags=("n-step", "off-policy", "control-variate"))
class NStepQSigma(NStepMixin, TabularControl):
    def __init__(self, *args, n=4, sigma=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.n, self.sigma = n, sigma

    def _backup(self, window, s2, a2, done):
        G = 0.0 if done else self.target(s2) @ self.Q[s2]
        for i in range(len(window) - 1, -1, -1):
            k = window[i]
            G = k.r + self.gamma * G
            if i > 0:
                pi = self.target(k.s)
                sigma = self.sigma(k.s, k.a) if callable(self.sigma) else self.sigma
                c = sigma * pi[k.a] / k.p + (1.0 - sigma) * pi[k.a]
                G = c * (G - self.Q[k.s, k.a]) + pi @ self.Q[k.s]
        s, a = window[0].s, window[0].a
        self.Q[s, a] += self._alpha(s, a) * (G - self.Q[s, a])
