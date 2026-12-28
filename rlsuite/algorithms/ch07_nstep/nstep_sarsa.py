"""n-step Sarsa and n-step Expected Sarsa.

Book:         S&B §7.2 (eqs. 7.4 to 7.8 and box).
Rule:         G = R_{t+1} + ... + gamma^{n-1} R_{t+n} + gamma^n B, with B = Q(S_{t+n}, A_{t+n}), or
              B = sum_a pi(a|S_{t+n}) Q(S_{t+n}, a) for `expected=True`. Move Q(S_t, A_t) towards G.
Convergence:  Same conditions as Sarsa (GLIE and Robbins-Monro steps).
Cost:         O(n) memory and O(n) per backup.
Pitfalls:     A single success updates the last n pairs, which speeds up sparse-reward tasks but also credits
              exploratory detours. Larger n needs smaller alpha.
Use when:     On-policy control with delayed rewards, when a simple method is preferred to traces.
Beyond S&B:   Used in A3C (Mnih et al., 2016) and Rainbow (Hessel et al., 2018), the latter off-policy without
              correction, which is biased but works for small n.
"""

from ...approach_utils.online import NStepMixin, TabularControl
from ...core.registry import register


@register("nstep_sarsa", book="7.2", kind="control", needs=("discrete",), tags=("n-step", "on-policy"))
class NStepSarsa(NStepMixin, TabularControl):
    next_action_first = True

    def __init__(self, *args, n=4, expected=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.n, self.expected = n, expected
        self.next_action_first = not expected

    def _backup(self, window, s2, a2, done):
        if done:
            G = 0.0
        else:
            G = self.behavior(s2) @ self.Q[s2] if self.expected else self.Q[s2, a2]
        for k in reversed(window):
            G = k.r + self.gamma * G
        s, a = window[0].s, window[0].a
        self.Q[s, a] += self._alpha(s, a) * (G - self.Q[s, a])
