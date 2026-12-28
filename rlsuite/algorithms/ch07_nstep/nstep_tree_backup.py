"""n-step tree backup: off-policy learning without importance sampling.

Book:         S&B §7.5 (eqs. 7.15 and 7.16, box).
Rule:         G_{t:h} = R_{t+1} + gamma sum_{a != A_{t+1}} pi(a|S_{t+1}) Q(S_{t+1},a)
                        + gamma pi(A_{t+1}|S_{t+1}) G_{t+1:h}.
              Actions not taken contribute their estimates; the one taken contributes the deeper return.
Convergence:  For any behaviour that visits all pairs, whatever its probabilities, which need not even be known
              (Precup, Sutton & Singh, 2000). The backup is a contraction with modulus at most gamma.
Cost:         O(n A) per backup.
Pitfalls:     The depth is effectively limited by prod pi(A|S): with a stochastic target policy over many
              actions, or a greedy one after exploration, it is little more than a one-step method.
Use when:     Off-policy control with unknown or poorly known behaviour probabilities.
Beyond S&B:   Its trace version is TB(lambda) (§12.10). Retrace replaces pi by min(1, pi/b) to cut less when the
              data are nearly on-policy.
"""

from ...approach_utils.online import NStepMixin, TabularControl
from ...core.registry import register


@register("nstep_tree_backup", book="7.5", kind="control", needs=("discrete",), tags=("n-step", "off-policy"))
class NStepTreeBackup(NStepMixin, TabularControl):
    def __init__(self, *args, n=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n

    def _backup(self, window, s2, a2, done):
        G = 0.0 if done else self.target(s2) @ self.Q[s2]
        for i in range(len(window) - 1, -1, -1):
            k = window[i]
            G = k.r + self.gamma * G
            if i > 0:
                pi = self.target(k.s)
                G = pi @ self.Q[k.s] + pi[k.a] * (G - self.Q[k.s, k.a])
        s, a = window[0].s, window[0].a
        self.Q[s, a] += self._alpha(s, a) * (G - self.Q[s, a])
