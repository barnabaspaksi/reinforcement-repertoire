"""Off-policy Monte Carlo control with weighted importance sampling.

Book:         S&B §5.7 (box).
Rule:         Backwards through the episode: C(S,A) += W, Q(S,A) += W/C (G - Q), pi(S) = greedy; stop if
              A_t != pi(S_t), otherwise W <- W / b(A_t|S_t).
Convergence:  Q -> q* and pi -> pi* if b is soft, so that every pair is visited infinitely often.
Cost:         O(1) per step after the episode ends.
Pitfalls:     It learns only from the greedy tails of episodes. When exploratory actions are frequent, the
              early part of long episodes is learned extremely slowly. This is the main reason to prefer TD.
              With optimistic initial values it can stall for ever: untried actions look greedy, so every tail is
              cut at once and nothing is learned to correct them. Set `q0` below all plausible returns.
Use when:     Short episodes with a soft logging policy; otherwise mostly of conceptual value.
Beyond S&B:   Watkins's Q(lambda) cuts traces for the same reason (§12.10). Tree backup (§7.5) and Retrace
              (Munos et al., 2016) keep learning after exploratory actions, without high variance.
"""

import numpy as np

from ...approach_utils.online import EpisodicMixin, TabularControl
from ...core.registry import register


@register("mc_off_policy_control", book="5.7", kind="control", needs=("discrete",),
          tags=("monte-carlo", "off-policy", "importance-sampling"))
class MCOffPolicyControl(EpisodicMixin, TabularControl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.C = np.zeros_like(self.Q)

    def _learn_episode(self, steps, s2, done):
        G, W = 0.0 if done else self.Q[s2].max(), 1.0
        for k in reversed(steps):
            G = k.r + self.gamma * G
            self.C[k.s, k.a] += W
            self.Q[k.s, k.a] += W / self.C[k.s, k.a] * (G - self.Q[k.s, k.a])
            if self.Q[k.s, k.a] < self.Q[k.s].max():
                break  # pi(A|S) = 0
            W /= k.p
