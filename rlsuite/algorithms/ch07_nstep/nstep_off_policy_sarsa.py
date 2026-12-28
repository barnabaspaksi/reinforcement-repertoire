"""Off-policy n-step Sarsa with importance sampling.

Book:         S&B §7.3 (eq. 7.11 and box).
Rule:         Q(S_t,A_t) <- Q(S_t,A_t) + alpha rho_{t+1:t+n} [G_{t:t+n} - Q(S_t,A_t)].
              The ratios start at t+1: A_t was taken, so there is nothing to correct for it. The target policy
              is greedy, or `target_epsilon`-greedy.
Convergence:  Unbiased for the target policy under coverage; converges with decreasing steps.
Cost:         O(n) per backup.
Pitfalls:     For a greedy target one exploratory action sets rho to zero and wastes the sample; without one,
              rho = prod 1/b grows geometrically. The step size must be small enough for the largest products.
Use when:     Behaviour close to the target and small n. Otherwise use tree backup or control variates.
Beyond S&B:   Retrace (Munos et al., 2016) truncates each ratio at 1, which bounds the variance and still
              converges for arbitrary behaviour policies.
"""

from ...approach_utils.online import NStepMixin, TabularControl
from ...core.registry import register


@register("nstep_off_policy_sarsa", book="7.3", kind="control", needs=("discrete",),
          tags=("n-step", "off-policy", "importance-sampling"))
class NStepOffPolicySarsa(NStepMixin, TabularControl):
    next_action_first = True

    def __init__(self, *args, n=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n

    def _update(self, s, a, r, s2, a2, done):
        self._ratio2 = 1.0 if done else self.target(s2)[a2] / self.p2
        super()._update(s, a, r, s2, a2, done)

    def _backup(self, window, s2, a2, done):
        G, rho = (0.0, 1.0) if done else (self.Q[s2, a2], self._ratio2)
        for i in range(len(window) - 1, -1, -1):
            k = window[i]
            G = k.r + self.gamma * G
            if i > 0:
                rho *= self.target(k.s)[k.a] / k.p
        s, a = window[0].s, window[0].a
        self.Q[s, a] += self._alpha(s, a) * rho * (G - self.Q[s, a])
