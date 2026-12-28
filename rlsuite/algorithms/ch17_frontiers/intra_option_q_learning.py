"""Intra-option Q-learning.

Book:         S&B §17.2.
Rule:         After every primitive step update each option o whose policy would have taken A in S:
              Q(S,o) <- Q(S,o) + alpha [R + gamma U(S',o) - Q(S,o)],
              U(s,o) = (1 - beta_o(s)) Q(s,o) + beta_o(s) max_{o'} Q(s,o').
Convergence:  To the same optimal option values as SMDP Q-learning, for deterministic Markov options under the
              usual conditions (Sutton, Precup & Singh, 1998, 1999).
Cost:         O(number of options) per primitive step.
Pitfalls:     Needs Markov options, i.e. termination may depend on the current state only, not on elapsed time.
              For stochastic option policies an importance ratio would be required.
Use when:     Many overlapping options: each step informs all consistent ones, even those never executed.
Beyond S&B:   The same off-policy idea underlies counterfactual learning for reward machines (Toro Icarte et al.,
              2022), where one step updates every automaton state.
"""

import numpy as np

from ...core.registry import register
from .smdp_q_learning import SMDPQLearning


@register("intra_option_q_learning", book="17.2", kind="control", needs=("discrete",),
          tags=("options", "hierarchical", "off-policy", "td"))
class IntraOptionQLearning(SMDPQLearning):
    def _update(self, s, a, r, s2, a2, done):
        best = 0.0 if done else self.Q[s2].max()
        for i, o in enumerate(self.options):
            if self.Q[s, i] > -np.inf and o.policy(s) == a:
                if done:
                    u = 0.0
                else:
                    beta = o.termination(s2)
                    u = beta * best + ((1.0 - beta) * self.Q[s2, i] if beta < 1.0 else 0.0)
                self.N[s, i] += 1
                self.Q[s, i] += self.alpha(int(self.N[s, i])) * (r + self.gamma * u - self.Q[s, i])
        if done or self.rng.random() < self.options[self._o].termination(s2):
            self._o = None
